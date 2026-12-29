//! `video_core/control/scheduler` (.h,.cpp) (upstream reference): runs the channels in turn, and goes back to those that wait.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use nx2_types::Fence;

use crate::classes::Class;
use crate::control::channel_state::Channel;
use crate::gpu::{Context, Gpu, Hold};
use crate::nx2_fast_draw::{self, Reason};

impl Context<'_> {
    /// `BindChannel`.
    pub(crate) fn bind_channel(&mut self) {
        let id = self.channel.id;
        if let Some(split) = self.shared.split.as_deref_mut() {
            // `Entry::Channel(id)` already calls `context.bind_channel()` -> `break_unsplit(Call)`
            // on the back thread, so only push an explicit `FastDrawBreak` when the channel stayed
            // the same.
            if !split.ring.select(id) {
                self.shared.break_fast_draw();
            }
            return;
        }
        nx2_fast_draw::break_unsplit(Reason::Call);
        if self.shared.renderer.is_rasterizer() && self.shared.bound_channel.replace(id) != Some(id)
        {
            self.with_renderer(Class::Threed, |renderer, state| renderer.bind_channel(id, state));
        }
    }

    /// Whether what the channel waits for is there. `HasPendingAcquire && CanResumeAcquire` for a semaphore.
    fn can_resume(&mut self) -> bool {
        match self.channel.hold {
            None => true,
            Some(Hold::Syncpoint { id, value }) => {
                Fence { id, value }.reached(self.shared.syncpoints.value(id))
            }
            Some(Hold::Memory { .. }) => self.can_resume_acquire(),
            Some(Hold::List { tick }) => self.is_list_done(tick),
        }
    }
}

impl Context<'_> {
    /// Whether the words of the list that the channel waits for are there.
    pub(crate) fn is_list_done(&mut self, tick: u64) -> bool {
        if !self.is_front() {
            return self.shared.renderer.is_gpu_tick_done(tick);
        }
        if self.channel.front.list.is_some() {
            return self.has_front_list();
        }
        self.shared.semaphores.wait_for_gpu_tick(tick);
        let Some(split) = self.shared.split.as_deref_mut() else {
            return true;
        };
        match split.view.gpu_tick_status(tick) {
            Some((true, _)) => true,
            Some((false, submitted)) => {
                if !submitted && !split.view.request_render_flush() {
                    split.ring.request_flush();
                }
                false
            }
            None => true,
        }
    }
}

impl Gpu {
    /// Opens a channel on an address space.
    pub fn open(&mut self, id: i32, space: u32) {
        self.open_with(id, space, Arc::default());
    }

    /// `InitChannel`. `suspensions` counts how often the channel stopped and went on, for whoever hands in lists.
    pub(crate) fn open_with(&mut self, id: i32, space: u32, suspensions: Arc<AtomicU64>) {
        let mut channel = Channel::new(id, space);
        channel.dma_pusher.suspensions = suspensions;
        if let Some(split) = &mut self.shared.split {
            if !self.shared.dirty_tables_synced {
                if let Some(Some((tables, key_mask))) = split.ring.run(move |back| {
                    back.gpu.open(id, space);
                    let res = back.gpu.channels.get(&id).map(|c| {
                        let key_mask = c
                            .engines
                            .maxwell_3d
                            .render_view_writes
                            .as_deref()
                            .map(crate::nx2_render_view::Writes::key_mask);
                        (c.engines.maxwell_3d.dirty.tables.clone(), key_mask)
                    });
                    if let Some((_, Some(km))) = &res {
                        back.gpu.shared.prepacked_key_mask = Some(*km);
                        if let Some(c) = back.gpu.channels.get_mut(&id)
                            && let Some(w) = c.engines.maxwell_3d.render_view_writes.as_deref_mut()
                        {
                            w.mark_key_mask_prepacked();
                        }
                    }
                    res
                }) {
                    for i in 0..crate::engines::maxwell_3d::NUM_REGS {
                        self.shared.state_pack_meta[i] = match &key_mask {
                            Some(km) => crate::gpu::pack_state_meta_with_key(
                                i,
                                tables[0][i],
                                tables[1][i],
                                km,
                            ),
                            None => crate::gpu::pack_state_meta(i, tables[0][i], tables[1][i]),
                        };
                    }
                    channel.engines.maxwell_3d.dirty.tables = tables;
                    self.shared.dirty_tables_synced = true;
                }
            } else {
                split.ring.defer(move |back| back.gpu.open(id, space));
                let tables = &mut channel.engines.maxwell_3d.dirty.tables;
                for (i, &meta) in self.shared.state_pack_meta.iter().enumerate() {
                    tables[0][i] = ((meta >> 16) & 0xff) as u8;
                    tables[1][i] = (meta >> 24) as u8;
                }
            }
        } else if self.shared.renderer.is_rasterizer() {
            Context { shared: &mut self.shared, channel: &mut channel }.with_renderer(
                Class::Threed,
                |renderer, state| {
                    renderer.initialize_channel(id, state);
                },
            );
        }
        self.channels.insert(id, channel);
    }

    /// `ReleaseChannel`.
    pub(crate) fn close(&mut self, id: i32) {
        self.shared.snapshot_copier.wait_all();
        if let Some(mut channel) = self.channels.remove(&id) {
            self.shared.semaphores.remove(id);
            if self.shared.split.is_some() {
                Context { shared: &mut self.shared, channel: &mut channel }.forget_list_words();
            }
            if let Some(split) = &mut self.shared.split {
                return split.ring.defer(move |back| back.gpu.close(id));
            }
            self.shared.renderer.release_channel(id);
            if self.shared.bound_channel == Some(id) {
                self.shared.bound_channel = None;
            }
        }
    }

    /// `StateAccess::Rebind` (gpu_trace/state.cpp) for each channel: tells the renderer of the constant buffers that a restored
    /// state has bound.
    pub(crate) fn rebind(&mut self) {
        if let Some(split) = &mut self.shared.split {
            split.lose_launches();
            split.ring.run(|back| back.gpu.rebind());
            return;
        }
        if !self.shared.renderer.is_rasterizer() {
            return;
        }
        for channel in self.channels.values_mut() {
            let mut context = Context { shared: &mut self.shared, channel };
            context.bind_channel();
            context.rebind_constant_buffers();
        }
    }

    /// `Push` and `ResumePending`: runs all channels until each is done or waits for something that no other channel does.
    /// Whether one did anything.
    pub fn run(&mut self) -> bool {
        self.run_channel_first(None)
    }

    /// `ResumePending` (`scheduler.cpp:69-94`): runs only suspended (`hold.is_some()`) channels
    /// whose wait condition is now met, looping until none makes progress.
    pub(crate) fn run_pending(&mut self) -> bool {
        let is_rasterizer = self.shared.renderer.is_rasterizer();
        let mut has_moved = false;
        loop {
            let mut moved = false;
            for channel in self.channels.values_mut() {
                if self.shared.is_stopping() {
                    break;
                }
                if channel.hold.is_none() || channel.waiting() == 0 {
                    continue;
                }
                let mut context = Context { shared: &mut self.shared, channel };
                if context.can_resume() {
                    context.bind_channel();
                    context.dispatch_calls();
                    moved = true;
                }
            }
            has_moved |= moved;
            if self.shared.is_stopping() {
                break;
            }
            let held = || self.channels.values().any(|channel| channel.hold.is_some());
            if !moved && (is_rasterizer || !held() || !self.shared.finish()) {
                break;
            }
        }
        if has_moved {
            self.shared.submit();
            self.shared.take_notes();
        }
        has_moved
    }

    /// `Push` followed by `ResumePending` (`scheduler.cpp:47-66`): runs the newly submitted
    /// channel `first` before iterating other channels, so a lower-numbered channel cannot
    /// overtake a higher-numbered channel whose submit arrived first.
    pub(crate) fn run_channel_first(&mut self, first: Option<i32>) -> bool {
        let is_rasterizer = self.shared.renderer.is_rasterizer();
        let mut has_moved = false;
        if let Some(id) = first
            && !self.shared.is_stopping()
            && let Some(channel) = self.channels.get_mut(&id)
        {
            let mut context = Context { shared: &mut self.shared, channel };
            if context.channel.waiting() > 0 && context.can_resume() {
                context.bind_channel();
                context.dispatch_calls();
                has_moved = true;
            }
        }
        loop {
            let mut moved = false;
            for channel in self.channels.values_mut() {
                if self.shared.is_stopping() {
                    break;
                }
                let mut context = Context { shared: &mut self.shared, channel };
                if context.channel.waiting() > 0 && context.can_resume() {
                    context.bind_channel();
                    context.dispatch_calls();
                    moved = true;
                }
            }
            has_moved |= moved;
            if self.shared.is_stopping() {
                break;
            }
            // What a channel waits for can be in the renderer's work. One that is written after the reference is asked again
            // after a while, as its scheduler does.
            let held = || self.channels.values().any(|channel| channel.hold.is_some());
            if !moved && (is_rasterizer || !held() || !self.shared.finish()) {
                break;
            }
        }
        self.shared.submit();
        self.shared.take_notes();
        has_moved
    }
}
