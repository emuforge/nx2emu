//! `video_core/control/channel_state` (.h, .cpp) of Lichii: one channel.
//!
//! SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project, 2022 yuzu Emulator Project; GPL-3.0-or-later.

use crate::dma_pusher::DmaPusher;
use crate::engines::Engines;
use crate::engines::puller::Puller;
use crate::gpu::Hold;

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
    /// What the channel waits for.
    pub hold: Option<Hold>,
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
            hold: None,
        }
    }

    /// Submits that are not done.
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.dma_pusher.dma_pushbuffer.len()
    }
}
