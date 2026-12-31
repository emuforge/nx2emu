//! `video_core/renderer_vulkan/async_draw_policy.h` (upstream reference).
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::time::{Duration, Instant};

/// Whether a draw whose graphics pipeline is still building may be skipped (asynchronous
/// shaders) instead of waiting for the build.
/// Native draws without depth always wait because they may populate persistent textures.
/// - `native`: the draw comes from a Switch 2 (native Turing macro) program.
/// - `depth_enabled`: the depth test is on for the draw. For a native draw also: it writes color
///   only into render targets first written in an earlier frame.
/// - `index_count`, `vertex_count`: of the draw.
/// - `discard_native`: allow skipping depth-tested native draws (`NX2EMU_ASYNC_DISCARD=1`).
#[must_use]
pub const fn can_discard_pending_draw(
    native: bool,
    depth_enabled: bool,
    index_count: u32,
    vertex_count: u32,
    discard_native: bool,
) -> bool {
    // Native draws can produce persistent resources, even with depth enabled. They are only
    // skipped when the user opts in (NX2EMU_ASYNC_DISCARD=1), trading a possible missing
    // effect for no stall while a new pipeline builds.
    if native {
        // Some titles build persistent font atlases with no
        // depth buffer and 30-672 vertices. Skipping a draw loses its glyph for the session.
        return discard_native && depth_enabled;
    }
    // Preserve the legacy async-shader heuristic.
    depth_enabled || (index_count > 6 && vertex_count > 6)
}

/// Whether a draw writes color, and only into render targets first written in an earlier frame,
/// so skipping it leaves last frame's image rather than an unwritten one.
/// - `count`: color outputs of the draw (rt_control.count).
/// - `map`: render target index of a color output (rt_control.Map).
/// - `writes`: whether the draw writes color into a render target index.
/// - `has_history`: whether a render target index was first written in an earlier frame.
pub fn color_writes_have_history(
    count: u32,
    map: impl Fn(u32) -> u32,
    writes: impl Fn(u32) -> bool,
    mut has_history: impl FnMut(u32) -> bool,
) -> bool {
    let mut writes_any = false;
    for i in 0..count {
        let rt_index = map(i);
        if !writes(rt_index) {
            continue;
        }
        if !has_history(rt_index) {
            return false;
        }
        writes_any = true;
    }
    writes_any
}

#[must_use]
pub const fn native_mesh_allows_skip(
    emulated_mesh: bool,
    writes_storage: bool,
    counts_samples: bool,
) -> bool {
    !emulated_mesh && !writes_storage && !counts_samples
}

/// How a native draw with an unbuilt pipeline is handled (the `native_async_draws` setting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativePendingMode {
    Wait,
    Bounded,
    Skip,
}

/// What to do with a native draw whose pipeline is still building.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeDrawAction {
    /// Use the pipeline; the draw waits for the build.
    Wait,
    /// Wait for the build up to the remaining budget, then skip if still unbuilt.
    WaitTimed,
    /// Drop the draw.
    Skip,
}

/// - `mode`: Wait, Bounded or Skip (`NX2EMU_ASYNC_DISCARD=1` passes Skip).
/// - `can_discard`: the legacy heuristic allows skipping this draw.
/// - `budget_left_us`: microseconds left of this frame's wait budget.
#[must_use]
pub const fn decide_native_pending(
    mode: NativePendingMode,
    can_discard: bool,
    budget_left_us: i64,
) -> NativeDrawAction {
    // A draw the heuristic keeps must be waited for whatever the mode is.
    if matches!(mode, NativePendingMode::Wait) || !can_discard {
        return NativeDrawAction::Wait;
    }
    if matches!(mode, NativePendingMode::Skip) || budget_left_us <= 0 {
        return NativeDrawAction::Skip;
    }
    NativeDrawAction::WaitTimed
}

/// Maximum time spent waiting on a single cold/unbuilt pipeline during a Bounded wait.
/// Fast GPL links and tiny shaders finish well within 0.5 ms, while capping a single
/// cold miss at 0.5 ms prevents bursts of new shaders from stalling the GPU thread.
pub const MAX_SINGLE_PIPELINE_WAIT_US: i64 = 500;

/// Waits for a pending pipeline at most what is left of this frame's wait budget, and takes the
/// time spent from it.
/// - `budget_left_us`: microseconds left of this frame's wait budget.
/// - `used_us`: adds the time spent, for the log.
/// - `wait_for`: waits up to the given time for the build; true once it is built.
///
/// Returns true when the pipeline is built.
pub fn wait_within_budget(
    budget_left_us: &mut i64,
    used_us: &mut i64,
    wait_for: impl FnOnce(Duration) -> bool,
) -> bool {
    if *budget_left_us <= 0 {
        return false;
    }
    let begin = Instant::now();
    let built = wait_for(Duration::from_micros(*budget_left_us as u64));
    let spent = begin.elapsed().as_nanos().div_ceil(1000) as i64;
    *budget_left_us -= spent;
    *used_us += spent;
    built
}

/// Like [`wait_within_budget`], but also caps a single pipeline wait at `max_single_wait_us`.
pub fn wait_within_capped_budget(
    budget_left_us: &mut i64,
    used_us: &mut i64,
    max_single_wait_us: i64,
    wait_for: impl FnOnce(Duration) -> bool,
) -> bool {
    if *budget_left_us <= 0 || max_single_wait_us <= 0 {
        return false;
    }
    let timeout_us = (*budget_left_us).min(max_single_wait_us);
    let begin = Instant::now();
    let built = wait_for(Duration::from_micros(timeout_us as u64));
    let spent = begin.elapsed().as_nanos().div_ceil(1000) as i64;
    *budget_left_us -= spent;
    *used_us += spent;
    built
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_within_capped_budget_limits_single_wait_timeout() {
        let mut budget = 4000;
        let mut used = 0;
        let mut seen = Duration::ZERO;
        let built = wait_within_capped_budget(
            &mut budget,
            &mut used,
            MAX_SINGLE_PIPELINE_WAIT_US,
            |timeout| {
                seen = timeout;
                false
            },
        );
        assert!(!built);
        assert_eq!(seen, Duration::from_micros(MAX_SINGLE_PIPELINE_WAIT_US as u64));
    }
}
