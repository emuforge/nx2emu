//! `video_core/delayed_destruction_ring` (.h) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

/// Container to push objects to be destroyed a few ticks in the future
pub struct DelayedDestructionRing<T, const TICKS_TO_DESTROY: usize> {
    index: usize,
    elements: [Vec<T>; TICKS_TO_DESTROY],
}

impl<T, const TICKS_TO_DESTROY: usize> Default for DelayedDestructionRing<T, TICKS_TO_DESTROY> {
    fn default() -> Self {
        Self { index: 0, elements: std::array::from_fn(|_| Vec::new()) }
    }
}

impl<T, const TICKS_TO_DESTROY: usize> DelayedDestructionRing<T, TICKS_TO_DESTROY> {
    pub fn tick(&mut self) {
        self.index = (self.index + 1) % TICKS_TO_DESTROY;
        self.elements[self.index].clear();
    }

    pub fn push(&mut self, object: T) {
        self.elements[self.index].push(object);
    }
}
