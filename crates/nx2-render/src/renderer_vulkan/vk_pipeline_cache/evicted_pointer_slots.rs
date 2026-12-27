//! `video_core/evicted_pointer_slots.h` (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

pub const NUM_PROGRAMS: usize = 6;
pub type Slots = [Vec<u64>; NUM_PROGRAMS];

/// The constant buffer slots each program of an evicted graphics pipeline bound as storage buffer
/// pointers, by pipeline key hash. Translating the pipeline again classifies a slot by what it
/// holds at that moment, and a slot that is null or unmapped then (around an area load) loses its
/// buffer: the new translation reads zeros through it for the rest of the session. Kept for the
/// next translation, the pipeline can't bind fewer pointers than the one it replaces.
#[derive(Default)]
pub struct EvictedPointerSlots {
    entries: BTreeMap<u64, Slots>,
}

impl EvictedPointerSlots {
    pub const MAX_ENTRIES: usize = 8192;

    /// Keeps the slots of a pipeline that bound any. When full, an arbitrary older entry goes.
    pub fn remember(&mut self, key_hash: u64, slots: &Slots) {
        if slots.iter().all(Vec::is_empty) {
            return;
        }
        if !self.entries.contains_key(&key_hash) && self.entries.len() >= Self::MAX_ENTRIES {
            self.entries.pop_first();
        }
        self.entries.insert(key_hash, slots.clone());
    }

    /// The slots kept for this pipeline, forgotten once taken
    #[must_use]
    pub fn take(&mut self, key_hash: u64) -> Option<Slots> {
        self.entries.remove(&key_hash)
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.entries.len()
    }
}
