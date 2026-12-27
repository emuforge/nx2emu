//! `video_core/texture_cache/dirty_layers.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

/// The layers set in a dirty-layer bitmap (64 to a word, bit i of word w for layer w * 64 + i), in
/// order. Layers past the bitmap's words are not set.
pub fn dirty_layer_list(dirty_layers: &[u64], num_layers: u32) -> Vec<u32> {
    let mut layers = Vec::new();
    for layer in 0..num_layers {
        if ((layer / 64) as usize) < dirty_layers.len()
            && (dirty_layers[(layer / 64) as usize] >> (layer % 64)) & 1 != 0
        {
            layers.push(layer);
        }
    }
    layers
}

/// ORs `words` into `into`, allocating nothing: the longer of the two ends up in `into`.
pub fn merge_dirty_layers(into: &mut Vec<u64>, words: &mut Vec<u64>) {
    if words.len() > into.len() {
        std::mem::swap(into, words);
    }
    for (index, word) in words.iter().enumerate() {
        into[index] |= *word;
    }
}

/// Takes a dirty-layer bitmap out for an upload of the layers it names, leaving it empty, as
/// clearing it before the upload did: a write during the upload (MarkLayersWritten) then starts a
/// bitmap of its own, which the upload leaves for the next refresh. If the upload fails, the
/// taken words go back into the bitmap, ORed with any such write's, so a retry uploads the same
/// layers; not when `all_dirty` says by then that the whole image is dirty, which an empty
/// bitmap stands for and the retry's whole upload covers.
///
/// C++ gives the words back in the destructor, when an exception passes. Here the upload returns an error, and the caller
/// calls [`TakenDirtyLayers::give_back`] with the bitmap, which is not borrowed in between.
pub struct TakenDirtyLayers {
    taken: Vec<u64>,
}

impl TakenDirtyLayers {
    pub fn new(bitmap: &mut Vec<u64>) -> Self {
        Self { taken: std::mem::take(bitmap) }
    }

    pub fn give_back(mut self, bitmap: &mut Vec<u64>, all_dirty: bool) {
        if !all_dirty {
            merge_dirty_layers(bitmap, &mut self.taken);
        }
    }

    pub fn words(&self) -> &[u64] {
        &self.taken
    }
}

/// A compact-layer image's refresh: uploads, through `upload`, the layers the bitmap names, or
/// every layer when it is empty (the whole image is dirty). The bitmap is taken out as by
/// TakenDirtyLayers, so a write during the upload starts a bitmap of its own, which a successful
/// upload leaves for the next refresh. If the upload fails, a bitmap that named some layers gets
/// them back, ORed with any such write's; one that stood for the whole image is left empty, so the
/// retry uploads the whole image again instead of only what was written during the upload.
///
/// `state` is what holds the bitmap; `bitmap` and `all_dirty` find them in it, as `upload` needs all of it.
pub fn upload_compact_layers<S: ?Sized, E>(
    state: &mut S,
    bitmap: impl Fn(&mut S) -> &mut Vec<u64>,
    num_layers: u32,
    all_dirty: impl FnOnce(&mut S) -> bool,
    upload: impl FnOnce(&mut S, &[u32]) -> Result<(), E>,
) -> Result<(), E> {
    let written = TakenDirtyLayers::new(bitmap(state));
    let whole = written.words().is_empty();
    let layers: Vec<u32> = if whole {
        (0..num_layers).collect()
    } else {
        dirty_layer_list(written.words(), num_layers)
    };
    if layers.is_empty() {
        return Ok(());
    }
    if let Err(error) = upload(state, &layers) {
        if whole {
            bitmap(state).clear();
        }
        let all_dirty = all_dirty(state);
        written.give_back(bitmap(state), all_dirty);
        return Err(error);
    }
    Ok(())
}
