//! `video_core/texture_cache/render_targets.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::hash::{Hash, Hasher};

use crate::texture_cache::types::{Extent2D, ImageViewId, NUM_RT};

/// Framebuffer properties used to lookup a framebuffer
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderTargets {
    pub color_buffer_ids: [ImageViewId; NUM_RT],
    pub depth_buffer_id: ImageViewId,
    pub draw_buffers: [u8; NUM_RT],
    pub size: Extent2D,
    pub is_rescaled: bool,
}

impl RenderTargets {
    pub fn with_color_slots(&self, slots: u8) -> Self {
        let mut result = *self;
        for (i, id) in result.color_buffer_ids.iter_mut().enumerate() {
            if slots & (1 << i) == 0 {
                *id = ImageViewId::default();
            }
        }
        result
    }

    pub fn for_color_clear(&self, slot: u32) -> Self {
        let mut result = self.with_color_slots((1u32 << slot) as u8);
        result.depth_buffer_id = ImageViewId::default();
        result
    }

    pub fn contains(&self, elements: &[ImageViewId]) -> bool {
        self.color_buffer_ids.iter().any(|item| elements.contains(item))
            || elements.contains(&self.depth_buffer_id)
    }
}

impl Hash for RenderTargets {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let mut value = u64::from(self.depth_buffer_id.index);
        for color_buffer_id in &self.color_buffer_ids {
            value ^= u64::from(color_buffer_id.index);
        }
        value ^= u64::from_le_bytes(self.draw_buffers);
        value ^= u64::from(self.size.width) | u64::from(self.size.height) << 32;
        state.write_u64(value);
    }
}
