//! `video_core/texture_cache/image_view_slots.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::{Index, IndexMut};

use crate::common::slot_vector::SlotVector;
use crate::texture_cache::types::ImageViewId;

pub struct ImageViewSlots<View> {
    base: SlotVector<View>,
    generations: Vec<u32>,
}

impl<View> Default for ImageViewSlots<View> {
    fn default() -> Self {
        Self { base: SlotVector::new(), generations: Vec::new() }
    }
}

impl<View> Index<ImageViewId> for ImageViewSlots<View> {
    type Output = View;
    #[inline]
    fn index(&self, id: ImageViewId) -> &View {
        &self.base[id]
    }
}

impl<View> IndexMut<ImageViewId> for ImageViewSlots<View> {
    #[inline]
    fn index_mut(&mut self, id: ImageViewId) -> &mut View {
        &mut self.base[id]
    }
}

impl<View> ImageViewSlots<View> {
    pub fn contains(&self, id: ImageViewId) -> bool {
        self.base.contains(id)
    }

    pub fn insert(&mut self, view: View) -> ImageViewId {
        let id = self.base.insert(view);
        if id.value() as usize >= self.generations.len() {
            self.generations.resize(id.value() as usize + 1, 0);
        }
        id
    }

    pub fn erase(&mut self, id: ImageViewId) {
        drop(self.take(id));
    }

    /// Erases the slot and gives its value, for what C++ does with `std::move(slots[id])` before `erase(id)`.
    pub fn take(&mut self, id: ImageViewId) -> View {
        let generation = &mut self.generations[id.value() as usize];
        *generation = generation.wrapping_add(1);
        self.base.take(id)
    }

    pub fn bump_generation(&mut self, id: ImageViewId) {
        if let Some(generation) = self.generations.get_mut(id.value() as usize) {
            *generation = generation.wrapping_add(1);
        }
    }

    pub fn generation(&self, id: ImageViewId) -> u32 {
        self.generations.get(id.value() as usize).copied().unwrap_or(0)
    }

    pub fn get_if_current(&mut self, id: ImageViewId, generation: u32) -> Option<&mut View> {
        if self.base.contains(id) && self.generation(id) == generation {
            Some(&mut self.base[id])
        } else {
            None
        }
    }

    /// Two different views at once, which C++ has with two references.
    pub fn get_two_mut(&mut self, a: ImageViewId, b: ImageViewId) -> (&mut View, &mut View) {
        self.base.get_two_mut(a, b)
    }
}
