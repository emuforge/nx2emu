//! `video_core/control/channel_state` (.h,.cpp) (upstream reference): one channel.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use crate::dma_pusher::DmaPusher;
use crate::engines::Engines;
use crate::engines::puller::Puller;
use crate::gpu::Hold;
use crate::split::ChannelFront;

/// `ChannelState`.
pub struct Channel {
    /// `bind_id`.
    pub id: i32,
    /// The number of its address space.
    pub(crate) space: u32,
    /// The engines.
    pub engines: Engines,
    pub(crate) dma_pusher: DmaPusher,
    pub(crate) puller: Puller,
    /// What the front of the split keeps.
    pub(crate) front: ChannelFront,
    /// What the channel waits for.
    pub hold: Option<Hold>,
    /// 4-entry direct-mapped GPU page -> device page cache `(gpu_page, map_serial, device_page)`
    /// for hot per-draw query/semaphore lookups (`promise`, `note_fast_draw_constant_data`).
    pub(crate) query_page_cache: [(u64, u64, u64); 4],
}

impl Channel {
    /// `Init`. [`crate::gpu::Gpu::open`] tells the renderer.
    pub(crate) fn new(id: i32, space: u32) -> Self {
        Self {
            id,
            space,
            engines: Engines::default(),
            dma_pusher: DmaPusher::default(),
            puller: Puller::default(),
            front: ChannelFront::default(),
            hold: None,
            query_page_cache: [(!0, 0, 0); 4],
        }
    }

    /// Submits that are not done.
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.dma_pusher.dma_pushbuffer.len()
    }
}
