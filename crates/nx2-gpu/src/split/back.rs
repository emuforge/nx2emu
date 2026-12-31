//! The back of the split: does what the front sent, in its order, with the engines and the renderer (`GpuSplit::RunBack`).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::Notes;
use super::ring::{Back, Batch, CbDataMeta, Entry, Next, StateBlockMeta};
use crate::classes::Class;
use crate::engines::maxwell_3d::{DirtyState, PrimitiveTopology};
use crate::gpu::{Context, Gpu};
use crate::gpu_written_lists::ListWords;
use crate::memory_manager::{DAddr, GPUVAddr};
use crate::nx2_fast_draw::{self, Reason};
use crate::renderer::View;

/// How long the back sleeps at most while a deferred command list read awaits a GPU tick.
const LOOK_AGAIN: Duration = Duration::from_micros(50);
/// How long the back sleeps at most when only pending fences remain (GPUFencingThread wakes
/// GPURender on completion, so 50 us polling is unnecessary).
const FENCE_LOOK_AGAIN: Duration = Duration::from_micros(250);

/// The words of a list, once they are known. `None` in it is that the copy from when the list was handed in is right.
pub(crate) type ListSlot = Arc<Mutex<Option<Option<ListWords>>>>;

/// What the back read of pages that the card writes lists into, by their places, for the next lists in them.
pub(crate) type ListPages = Arc<Mutex<HashMap<DAddr, ListPage>>>;

pub(crate) struct ListPage {
    /// [`crate::renderer::View::list_page_writes`] when it was read.
    pub writes: u64,
    /// Where in the page `bytes` begin.
    pub begin: u32,
    pub bytes: Vec<u8>,
}

/// A page of lists.
pub(super) const LIST_PAGE: u64 = 0x1000;
/// Pages are forgotten when there are more.
const LIST_PAGES: usize = 2048;

/// A command list that the front waits for.
pub(crate) struct ListRead {
    pub channel: i32,
    pub at: GPUVAddr,
    /// In words.
    pub size: usize,
    /// The front has a copy of its words that is right unless the card or an image wrote them.
    pub is_copied: bool,
    pub slot: ListSlot,
    /// The card copies it until it has reached this.
    pub tick: Option<u64>,
}

/// What the back works with.
pub(crate) struct BackState {
    pub gpu: Gpu,
    /// The channel that entries are for.
    current: i32,
    lists: Vec<ListRead>,
    pages: ListPages,
    view: Arc<dyn View>,
    notes: Arc<Mutex<Notes>>,
    /// Methods are left out once it is set.
    ending: Arc<AtomicBool>,
}

impl BackState {
    pub fn new(
        mut gpu: Gpu,
        view: Arc<dyn View>,
        pages: ListPages,
        notes: Arc<Mutex<Notes>>,
        ending: Arc<AtomicBool>,
    ) -> Self {
        gpu.shared.renderer.set_split_active(true);
        Self { gpu, current: 0, lists: Vec::new(), pages, view, notes, ending }
    }

    pub fn run(mut self, mut ring: Back<Self>) {
        nx2_types::affinity::pin_gpu_back();
        let mut batches_since_tell: u32 = 0;
        let mut is_quiet = false;
        let mut batch_open = false;
        loop {
            let next = match ring.try_next() {
                Some(next) => next,
                None => {
                    if batch_open {
                        self.gpu.shared.renderer.end_batch();
                        batch_open = false;
                    }
                    if batches_since_tell != 0 {
                        self.tell();
                        batches_since_tell = 0;
                    }
                    let has_lists = !self.lists.is_empty();
                    if has_lists || ring.take_flush_request() {
                        self.gpu.shared.renderer.flush_deferred();
                    }
                    let has_waits = has_lists
                        || self
                            .view
                            .has_unlanded_fences()
                            .unwrap_or_else(|| self.gpu.shared.renderer.has_pending_fences());
                    let wait = if has_lists {
                        Some(LOOK_AGAIN)
                    } else if has_waits {
                        Some(FENCE_LOOK_AGAIN)
                    } else {
                        None
                    };
                    let start = Instant::now();
                    let next = match ring.spin_for_next(wait) {
                        Some(next) => next,
                        None => {
                            // Flush immediately when the front asked for one, is sleeping, or
                            // GPU-written command lists are waiting. While the front is actively
                            // producing the next batch, respect the deferred flush window so brief
                            // ring pauses do not chop active render passes into micro-submits.
                            if ring.take_flush_request() || ring.front_sleeps() || has_lists {
                                self.gpu.shared.renderer.flush_deferred();
                                is_quiet = true;
                            } else if !is_quiet {
                                self.gpu.shared.renderer.flush_deferred_if_due();
                                if !self.gpu.shared.renderer.has_pending_fences() {
                                    is_quiet = true;
                                }
                            }
                            ring.park_for_next(wait, start)
                        }
                    };
                    let time = start.elapsed();
                    if time > Duration::from_micros(2) {
                        let us = time.as_micros() as u64;
                        let what = match (ring.front_sleeps(), has_waits) {
                            (true, true) => {
                                if crate::perf_counters::enabled() {
                                    crate::perf_counters::WAITS.back_both_wait_us.add(us);
                                }
                                "both sleep, and the card has work somebody waits for"
                            }
                            (true, false) => {
                                if crate::perf_counters::enabled() {
                                    crate::perf_counters::WAITS.back_both_us.add(us);
                                }
                                "both sleep"
                            }
                            (false, true) => {
                                if crate::perf_counters::enabled() {
                                    crate::perf_counters::WAITS.back_front_wait_us.add(us);
                                }
                                "the front works, and the card has work somebody waits for"
                            }
                            (false, false) => {
                                if crate::perf_counters::enabled() {
                                    crate::perf_counters::WAITS.back_front_us.add(us);
                                }
                                "the front works"
                            }
                        };
                        self.notes
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .waits
                            .add(what, time);
                    }
                    next
                }
            };
            match next {
                Next::Batch(mut batch) => {
                    is_quiet = false;
                    if !batch_open {
                        self.gpu.shared.renderer.begin_batch();
                        batch_open = true;
                    }
                    self.take(&mut batch, &ring);
                    ring.done(batch);
                    if ring.take_flush_request() {
                        self.gpu.shared.renderer.end_batch();
                        batch_open = false;
                        self.gpu.shared.renderer.flush_deferred();
                    }
                    batches_since_tell += 1;
                }
                Next::Nothing => {
                    if batch_open {
                        self.gpu.shared.renderer.end_batch();
                        batch_open = false;
                    }
                    if ring.take_flush_request() {
                        self.gpu.shared.renderer.flush_deferred();
                    }
                }
                Next::End => {
                    if batch_open {
                        self.gpu.shared.renderer.end_batch();
                    }
                    self.tell();
                    break;
                }
            }
            if ring.has_urgent() {
                if batch_open {
                    self.gpu.shared.renderer.end_batch();
                    batch_open = false;
                }
                for call in ring.urgent() {
                    call(&mut self);
                }
            }
            let check_fences =
                !batch_open || !self.lists.is_empty() || (batches_since_tell & 3) == 0;
            if check_fences {
                let unlanded = self
                    .view
                    .has_unlanded_fences()
                    .unwrap_or_else(|| self.gpu.shared.renderer.has_pending_fences());
                if unlanded {
                    self.gpu.shared.renderer.release_fences(false);
                    let still_unlanded = self
                        .view
                        .has_unlanded_fences()
                        .unwrap_or_else(|| self.gpu.shared.renderer.has_pending_fences());
                    if !still_unlanded {
                        ring.mark_fences_landed();
                    }
                } else {
                    ring.mark_fences_landed();
                }
            }
            if !self.lists.is_empty() {
                self.read_lists();
            }
            if batches_since_tell >= 256 {
                self.tell();
                batches_since_tell = 0;
            }
        }
    }

    /// Calls `f` with the channel that entries are for. `None` when there is none.
    pub fn context<R>(&mut self, f: impl FnOnce(&mut Context<'_>) -> R) -> Option<R> {
        self.context_of(self.current, f)
    }

    pub fn context_of<R>(
        &mut self,
        channel: i32,
        f: impl FnOnce(&mut Context<'_>) -> R,
    ) -> Option<R> {
        let channel = self.gpu.channels.get_mut(&channel)?;
        Some(f(&mut Context { shared: &mut self.gpu.shared, channel }))
    }

    fn take(&mut self, batch: &mut Batch<Self>, ring: &Back<Self>) {
        let is_ending = self.ending.load(Ordering::Relaxed);
        let entries = &batch.entries[..];
        let mut words = &batch.words[..];
        let state_writes = &batch.state_writes[..];
        let state_blocks = &batch.state_blocks[..];
        let cb_words = &batch.cb_words[..];
        let cb_blocks = &batch.cb_blocks[..];
        let calls = &mut batch.calls[..];
        let mut pos = batch.start;
        let mut last_progress = pos;
        let mut idx = 0usize;
        while idx < entries.len() {
            let entry = entries[idx];
            idx += 1;
            let step = entry.positions();
            match entry {
                Entry::Call(call_idx) => {
                    if let Some(f) = calls[call_idx as usize].take() {
                        f(self);
                    }
                }
                Entry::FastDrawBreak => nx2_fast_draw::break_unsplit(Reason::Call),
                Entry::FastDrawSync => nx2_fast_draw::note_sync(),
                Entry::EndOfCommandList => {
                    self.gpu.shared.renderer.flush_commands();
                    if self.view.has_unlanded_fences() != Some(false) {
                        self.gpu.shared.renderer.release_fences(false);
                    }
                }
                Entry::NoteOwedListWord { device, value } => {
                    self.gpu.shared.renderer.nx2_note_owed_list_word(device, value);
                }
                Entry::ReleaseListSlot(slot) => {
                    self.gpu.shared.renderer.nx2_release_list_slot(slot);
                }
                Entry::SignalSyncPoint(id) => {
                    self.context(|context| context.signal_sync_point(id));
                }
                Entry::WaitForIdle => {
                    self.context(|context| context.wait_for_idle());
                }
                Entry::Channel(id) => {
                    self.current = id;
                    self.context(|context| context.bind_channel());
                }
                first => {
                    let Some(channel) = self.gpu.channels.get_mut(&self.current) else {
                        if let Entry::Multi { count, .. } = first {
                            words = &words[count as usize..];
                        }
                        pos += step;
                        if ring.waiting_target() <= pos {
                            ring.notify_mid_batch(pos);
                            last_progress = pos;
                        }
                        continue;
                    };
                    let mut context = Context { shared: &mut self.gpu.shared, channel };
                    context.do_entry(
                        first,
                        &mut words,
                        state_writes,
                        state_blocks,
                        cb_words,
                        cb_blocks,
                        is_ending,
                    );
                    pos += step;
                    if ring.waiting_target() <= pos {
                        ring.notify_mid_batch(pos);
                        last_progress = pos;
                    } else if pos - last_progress >= 64 {
                        ring.publish_progress(pos);
                        last_progress = pos;
                    }
                    // Single-match inner loop over channel-scoped 16-byte `Copy` entries.
                    while idx < entries.len() {
                        let next = entries[idx];
                        idx += 1;
                        let next_step = match next {
                            Entry::Call(call_idx) => {
                                if let Some(f) = calls[call_idx as usize].take() {
                                    f(self);
                                }
                                pos += 1;
                                if ring.waiting_target() <= pos {
                                    ring.notify_mid_batch(pos);
                                    last_progress = pos;
                                }
                                break;
                            }
                            Entry::Channel(id) => {
                                self.current = id;
                                self.context(|context| context.bind_channel());
                                pos += 1;
                                if ring.waiting_target() <= pos {
                                    ring.notify_mid_batch(pos);
                                    last_progress = pos;
                                }
                                break;
                            }
                            Entry::FastDrawBreak => {
                                nx2_fast_draw::break_unsplit(Reason::Call);
                                1
                            }
                            Entry::FastDrawSync => {
                                nx2_fast_draw::note_sync();
                                1
                            }
                            Entry::NoteOwedListWord { device, value } => {
                                context.shared.renderer.nx2_note_owed_list_word(device, value);
                                1
                            }
                            Entry::ReleaseListSlot(slot) => {
                                context.shared.renderer.nx2_release_list_slot(slot);
                                1
                            }
                            Entry::SignalSyncPoint(id) => {
                                context.signal_sync_point(id);
                                1
                            }
                            Entry::WaitForIdle => {
                                context.wait_for_idle();
                                1
                            }
                            Entry::Multi { class, method, count, pending } => {
                                let (these, rest) = words.split_at(count as usize);
                                words = rest;
                                if !is_ending {
                                    context.do_multi_method(
                                        class,
                                        method.into(),
                                        these,
                                        pending as usize,
                                    );
                                }
                                1
                            }
                            Entry::StateBlock { count, .. } | Entry::CbData { count, .. }
                                if is_ending =>
                            {
                                u64::from(count)
                            }
                            Entry::AddInstances { count, .. } if is_ending => u64::from(count),
                            _ if is_ending => 1,
                            Entry::StateBlock { index, .. } => {
                                let meta = state_blocks[index as usize];
                                let slice = &state_writes[meta.start as usize
                                    ..meta.start as usize + meta.count as usize];
                                context.maxwell_3d_store_state_registers(
                                    slice,
                                    meta.has_fast_draw_break,
                                    meta.first_break_method,
                                    meta.groups,
                                    meta.dirty_bits,
                                );
                                u64::from(meta.count)
                            }
                            Entry::CbData { index, .. } => {
                                let meta = cb_blocks[index as usize];
                                let slice = &cb_words[meta.start as usize
                                    ..meta.start as usize + meta.count as usize];
                                context.maxwell_3d_write_cb_block(
                                    meta.base_offset,
                                    meta.slot_mask,
                                    meta.slot_last,
                                    slice,
                                    meta.draw_pending,
                                );
                                u64::from(meta.count)
                            }
                            Entry::CbBind { stage, raw_config, draw_pending } => {
                                context.maxwell_3d_bind_cb_fast(
                                    usize::from(stage),
                                    raw_config,
                                    draw_pending,
                                );
                                1
                            }
                            Entry::Method {
                                class: Class::Threed,
                                method,
                                argument,
                                is_last_call,
                            } => {
                                context.maxwell_3d_call_method_back(
                                    method.into(),
                                    argument,
                                    is_last_call,
                                );
                                1
                            }
                            Entry::Method { class, method, argument, is_last_call } => {
                                context.do_method(class, method.into(), argument, is_last_call);
                                1
                            }
                            Entry::AddInstances { count, topology } => {
                                let maxwell_3d = &mut context.channel.engines.maxwell_3d;
                                maxwell_3d.regs.draw.begin = (maxwell_3d.regs.draw.begin & !0xffff)
                                    | (topology & 0xffff)
                                    | (1 << 26);
                                let draw_begin = crate::engines::draw_manager::DRAW_BEGIN;
                                let DirtyState { flags, tables } = &mut maxwell_3d.dirty;
                                flags.set(usize::from(tables[0][draw_begin]));
                                flags.set(usize::from(tables[1][draw_begin]));
                                if let Some(rv) = &mut maxwell_3d.render_view_writes {
                                    rv.note(draw_begin as u32);
                                }
                                maxwell_3d
                                    .draw_manager
                                    .add_deferred_instances(PrimitiveTopology(topology), count);
                                u64::from(count)
                            }
                            Entry::EndOfMacro => {
                                context.draw_deferred(false);
                                1
                            }
                            Entry::EndOfCommandList => {
                                context.shared.renderer.flush_commands();
                                if self.view.has_unlanded_fences() != Some(false) {
                                    context.release_fences(false);
                                }
                                1
                            }
                        };
                        pos += next_step;
                        if pos - last_progress >= 64 {
                            if ring.waiting_target() <= pos {
                                ring.notify_mid_batch(pos);
                                last_progress = pos;
                            } else if pos - last_progress >= 256 {
                                ring.publish_progress(pos);
                                last_progress = pos;
                            }
                        }
                    }
                    continue;
                }
            }
            pos += step;
            if ring.waiting_target() <= pos {
                ring.notify_mid_batch(pos);
                last_progress = pos;
            } else if pos - last_progress >= 64 {
                ring.publish_progress(pos);
                last_progress = pos;
            }
        }
        debug_assert_eq!(pos, batch.end);
    }

    /// Takes on a list that the front waits for.
    pub fn read_list(&mut self, read: ListRead) {
        self.lists.push(read);
    }

    /// Gives the front the lists whose words are there now.
    pub fn read_lists(&mut self) {
        if self.lists.is_empty() {
            return;
        }
        let mut lists = std::mem::take(&mut self.lists);
        lists.retain_mut(|read| !self.is_read(read));
        self.lists = lists;
    }

    fn is_read(&mut self, read: &mut ListRead) -> bool {
        if let Some(tick) = read.tick
            && !self.gpu.shared.renderer.is_gpu_tick_done(tick)
        {
            return false;
        }
        let ListRead { at, size, is_copied, .. } = *read;
        let words = self.context_of(read.channel, |context| context.read_list(at, size, is_copied));
        let answer = match words {
            Some(Some(ListWords::Later(tick))) => {
                read.tick = Some(tick);
                self.gpu.shared.renderer.flush_deferred();
                return false;
            }
            Some(answer) => answer,
            None => Some(ListWords::Unmapped),
        };
        let pages: Vec<DAddr> = self
            .context_of(read.channel, |context| {
                let end = at + (size as u64) * 4;
                let mut out = Vec::new();
                let mut addr = at & !(LIST_PAGE - 1);
                while addr < end {
                    if let Some(place) = context.gpu_memory().gpu_to_cpu_address(addr) {
                        out.push(place & !(LIST_PAGE - 1));
                    }
                    addr += LIST_PAGE;
                }
                out
            })
            .unwrap_or_default();
        for page in pages {
            self.keep_page(page);
        }
        *read.slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(answer);
        self.gpu.shared.semaphores.wake();
        true
    }

    /// Lets the front read a page that the card wrote.
    fn keep_page(&mut self, page: DAddr) {
        let writes = self.view.list_page_writes(page);
        let mut pages = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
        if pages.get(&page).is_some_and(|known| known.writes == writes) {
            return;
        }
        match self.gpu.shared.renderer.gpu_written_command_list_page(page) {
            Some((begin, bytes)) => {
                if pages.len() >= LIST_PAGES {
                    pages.clear();
                }
                pages.insert(page, ListPage { writes, begin, bytes });
            }
            None => _ = pages.remove(&page),
        }
    }

    /// Lets the front have the counts, and what was not understood.
    pub fn tell(&mut self) {
        let shared = &mut self.gpu.shared;
        shared.flush_unknown_method_cache();
        let notes = &mut *self.notes.lock().unwrap_or_else(PoisonError::into_inner);
        notes.counts += std::mem::take(&mut shared.counts);
        for (from, to) in
            [(&mut shared.unknown, &mut notes.unknown), (&mut shared.missing, &mut notes.missing)]
        {
            for (what, count) in std::mem::take(from) {
                *to.entry(what).or_default() += count;
            }
        }
    }

    /// Waits until the card did all that was sent to it. The front reads its lists then.
    pub fn finish(&mut self) {
        self.gpu.shared.busy = true;
        self.gpu.shared.finish();
        self.read_lists();
        self.tell();
    }
}

impl Context<'_> {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn do_entry(
        &mut self,
        entry: Entry,
        words: &mut &[u32],
        state_writes: &[u64],
        state_blocks: &[StateBlockMeta],
        cb_words: &[u32],
        cb_blocks: &[CbDataMeta],
        is_ending: bool,
    ) {
        match entry {
            Entry::Multi { class, method, count, pending } => {
                let (these, rest) = words.split_at(count as usize);
                *words = rest;
                if !is_ending {
                    self.do_multi_method(class, method.into(), these, pending as usize);
                }
            }
            _ if is_ending => {}
            Entry::Method { class, method, argument, is_last_call } => {
                self.do_method(class, method.into(), argument, is_last_call);
            }
            Entry::StateBlock { index, .. } => {
                let meta = state_blocks[index as usize];
                let slice =
                    &state_writes[meta.start as usize..meta.start as usize + meta.count as usize];
                self.maxwell_3d_store_state_registers(
                    slice,
                    meta.has_fast_draw_break,
                    meta.first_break_method,
                    meta.groups,
                    meta.dirty_bits,
                );
            }
            Entry::CbData { index, .. } => {
                let meta = cb_blocks[index as usize];
                let slice =
                    &cb_words[meta.start as usize..meta.start as usize + meta.count as usize];
                self.maxwell_3d_write_cb_block(
                    meta.base_offset,
                    meta.slot_mask,
                    meta.slot_last,
                    slice,
                    meta.draw_pending,
                );
            }
            Entry::CbBind { stage, raw_config, draw_pending } => {
                self.maxwell_3d_bind_cb_fast(usize::from(stage), raw_config, draw_pending);
            }
            Entry::AddInstances { count, topology } => {
                let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                maxwell_3d.regs.draw.begin =
                    (maxwell_3d.regs.draw.begin & !0xffff) | (topology & 0xffff) | (1 << 26);
                let draw_begin = crate::engines::draw_manager::DRAW_BEGIN;
                let DirtyState { flags, tables } = &mut maxwell_3d.dirty;
                flags.set(usize::from(tables[0][draw_begin]));
                flags.set(usize::from(tables[1][draw_begin]));
                if let Some(rv) = &mut maxwell_3d.render_view_writes {
                    rv.note(draw_begin as u32);
                }
                maxwell_3d.draw_manager.add_deferred_instances(PrimitiveTopology(topology), count);
            }
            Entry::EndOfMacro => self.draw_deferred(false),
            Entry::EndOfCommandList => {
                self.shared.renderer.flush_commands();
                self.release_fences(false);
            }
            Entry::Call(_)
            | Entry::Channel(_)
            | Entry::FastDrawBreak
            | Entry::FastDrawSync
            | Entry::NoteOwedListWord { .. }
            | Entry::ReleaseListSlot(_)
            | Entry::SignalSyncPoint(_)
            | Entry::WaitForIdle => {}
        }
    }

    /// `CallMethod` for the class. Macros and what they keep are the front's.
    fn do_method(&mut self, class: Class, method: usize, argument: u32, is_last_call: bool) {
        // Only the 3D engine ends the reuse of draws itself (`reports_fast_draw_breaks`), and the puller's methods do.
        if !matches!(class, Class::Threed | Class::Channel) {
            nx2_fast_draw::break_unsplit(Reason::OtherEngine);
        }
        match class {
            Class::Threed => self.maxwell_3d_call_method_back(method, argument, is_last_call),
            Class::Compute => {
                self.kepler_compute_call_method(method, argument, is_last_call, &mut []);
            }
            Class::Upload => self.kepler_memory_call_method(method, argument, is_last_call),
            Class::Twod => self.fermi_2d_call_method(method, argument),
            Class::Copy => self.maxwell_dma_call_method(method, argument),
            Class::Channel => self.call_puller_method(method, argument, 0),
        }
    }

    /// `CallMultiMethod` for the class.
    fn do_multi_method(&mut self, class: Class, method: usize, words: &[u32], pending: usize) {
        if class != Class::Threed {
            nx2_fast_draw::break_unsplit(Reason::OtherEngine);
        }
        match class {
            Class::Threed => self.maxwell_3d_call_multi_method(method, words, pending, &mut []),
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

    /// The words of a list that the card, an image or a report may have written. `None` when nothing did, and the front's
    /// copy is right.
    fn read_list(&mut self, at: GPUVAddr, size: usize, is_copied: bool) -> Option<ListWords> {
        let is_gpu_written = self.is_gpu_written_commands(at, size * 4);
        let is_image_written =
            self.flush_cached_commands(at, size * 4, !is_copied || is_gpu_written);
        if is_gpu_written && !is_image_written {
            return Some(self.read_gpu_written_commands(at, size));
        }
        if is_copied && !is_image_written {
            return None;
        }
        let mut bytes = vec![0; size * 4];
        Some(match self.read_block_unsafe(at, &mut bytes) {
            true => ListWords::Words(crate::trace::words(&bytes)),
            false => ListWords::Unmapped,
        })
    }
}
