//! `video_core/buffer_cache/uniform_cache_history` (.h) (upstream reference).
//!
//! SPDX-License-Identifier: GPL-3.0-or-later

pub fn advance_uniform_cache_history<T: Copy + Default, const N: usize>(history: &mut [T; N]) {
    const { assert!(N > 0) };
    // The destination overlaps to the right: forward copy is not valid here.
    history.copy_within(0..N - 1, 1);
    history[0] = T::default();
}
