//! The slots and placeholders of `video_core/nx2_list_indirect` (.h) of Lichii: command lists
//! written by the GPU, whose words the host GPU takes over. The tagged macro run belongs to the
//! engines.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

/// Slots the back keeps snapshots of list words in, and the words a slot holds.
pub const SLOT_COUNT: u32 = 4096;
pub const SLOT_WORDS: u32 = 3;

/// The value the front carries for word `word` of the list in `slot`. A real grid never has a
/// width this large.
pub const PLACEHOLDER_MAGIC: u32 = 0xF1A9_0000;
const _: () = assert!((SLOT_COUNT << 2) <= 0x10000);

#[must_use]
pub const fn placeholder(slot: u32, word: u32) -> u32 {
    PLACEHOLDER_MAGIC | (slot << 2) | word
}

#[must_use]
pub const fn placeholder_slot(value: u32) -> u32 {
    (value & 0xFFFF) >> 2
}

/// The guest can write any word where placeholders go: one with the magic that names a slot past
/// the last is none.
#[must_use]
pub const fn is_placeholder(value: u32) -> bool {
    (value & 0xFFFF_0000) == PLACEHOLDER_MAGIC
        && (value & 3) < SLOT_WORDS
        && placeholder_slot(value) < SLOT_COUNT
}

#[must_use]
pub const fn placeholder_word(value: u32) -> u32 {
    value & 3
}

/// The slot whose three words a QMD's grid (words 12-14) is, if it is one.
#[must_use]
pub fn grid_slot(x: u32, y: u32, z: u32) -> Option<u32> {
    if !is_placeholder(x) || x != placeholder(placeholder_slot(x), 0) {
        return None;
    }
    let slot = placeholder_slot(x);
    (y == placeholder(slot, 1) && z == placeholder(slot, 2)).then_some(slot)
}
