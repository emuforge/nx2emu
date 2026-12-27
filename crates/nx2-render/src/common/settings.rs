//! `common/settings.h` and `common/settings.cpp` (upstream reference): the settings that the renderer reads.
//!
//! [`set_values`] takes those that a player can choose, when a renderer starts. None of them is `runtime_modifiable`
//! in C++, so a change needs a new start. The others stay at the desktop's defaults.
//!
//! Left out: `ResolutionScaleLockedTo1X` (settings.cpp:451-460), which is for four single games.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::Deref;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicPtr, AtomicU8, Ordering};

use nx2_types::{Anisotropy, GpuAccuracy, MemoryUse, Resolution, Settings, TextureCompression};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolutionScalingInfo {
    pub up_scale: u32,
    pub down_shift: u32,
    pub up_factor: f32,
    pub down_factor: f32,
    pub active: bool,
    pub downscale: bool,
}

impl ResolutionScalingInfo {
    pub const fn scale_up_s32(&self, value: i32) -> i32 {
        if value == 0 {
            return 0;
        }
        let scaled = value.wrapping_mul(self.up_scale as i32) >> self.down_shift as i32;
        if scaled > 1 { scaled } else { 1 }
    }

    pub const fn scale_up(&self, value: u32) -> u32 {
        if value == 0 {
            return 0;
        }
        let scaled = value.wrapping_mul(self.up_scale) >> self.down_shift;
        if scaled > 1 { scaled } else { 1 }
    }
}

/// `TranslateResolutionInfo`
#[must_use]
pub const fn translate_resolution_info(resolution: Resolution) -> ResolutionScalingInfo {
    let (up_scale, down_shift) = resolution.scale();
    let unit = 1_u32 << down_shift;
    ResolutionScalingInfo {
        up_scale,
        down_shift,
        up_factor: up_scale as f32 / unit as f32,
        down_factor: unit as f32 / up_scale as f32,
        active: up_scale != 1 || down_shift != 0,
        downscale: up_scale < unit,
    }
}

/// `AstcRecompression`: what a card without ASTC gets such textures as.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AstcRecompression {
    Uncompressed,
    Bc1,
    #[default]
    Bc3,
}

/// `VramUsageMode`: how much of the card's memory the caches may fill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VramUsageMode {
    #[default]
    Conservative,
    Aggressive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AstcDecodeMode {
    Cpu,
    Gpu,
    CpuAsynchronous,
}

/// `AnisotropyMode`: how much is added to the anisotropic filtering that a game asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AnisotropyMode {
    #[default]
    Automatic,
    Default,
    X2,
    X4,
    X8,
    X16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuUnswizzleSize {
    VerySmall,
    Small,
    Normal,
    Large,
    VeryLarge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuUnswizzle {
    VeryLow,
    Low,
    Normal,
    Medium,
    High,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuUnswizzleChunk {
    VeryLow,
    Low,
    Normal,
    Medium,
    High,
}

/// `Settings::Values`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Values {
    pub resolution_info: ResolutionScalingInfo,
    pub accelerate_astc: AstcDecodeMode,
    pub astc_recompression: AstcRecompression,
    pub vram_usage_mode: VramUsageMode,
    pub max_anisotropy: AnisotropyMode,
    pub use_asynchronous_shaders: bool,
    pub gpu_accuracy: GpuAccuracy,
    pub barrier_feedback_loops: bool,
    pub fix_bloom_effects: bool,
    pub use_reactive_flushing: bool,
    pub gpu_unswizzle_enabled: bool,
    pub gpu_unswizzle_texture_size: GpuUnswizzleSize,
    pub gpu_unswizzle_stream_size: GpuUnswizzle,
    pub gpu_unswizzle_chunk_size: GpuUnswizzleChunk,
}

static DEFAULTS: Values = Values {
    resolution_info: translate_resolution_info(Resolution::Native),
    accelerate_astc: AstcDecodeMode::Gpu,
    astc_recompression: AstcRecompression::Bc3,
    vram_usage_mode: VramUsageMode::Conservative,
    max_anisotropy: AnisotropyMode::Automatic,
    use_asynchronous_shaders: true,
    gpu_accuracy: GpuAccuracy::High,
    barrier_feedback_loops: true,
    fix_bloom_effects: false,
    use_reactive_flushing: true,
    gpu_unswizzle_enabled: false,
    gpu_unswizzle_texture_size: GpuUnswizzleSize::Large,
    gpu_unswizzle_stream_size: GpuUnswizzle::Medium,
    gpu_unswizzle_chunk_size: GpuUnswizzleChunk::Medium,
};

/// What the last start chose, or null for [`DEFAULTS`].
static CURRENT: AtomicPtr<Values> = AtomicPtr::new(std::ptr::null_mut());

/// Reads as the [`Values`] of the last start.
pub struct Current;

impl Deref for Current {
    type Target = Values;

    fn deref(&self) -> &Values {
        // SAFETY: null, or a box that `set_values` leaked and nothing changes.
        unsafe { CURRENT.load(Ordering::Acquire).as_ref() }.unwrap_or(&DEFAULTS)
    }
}

/// `Settings::values`
#[allow(non_upper_case_globals)]
pub static values: Current = Current;

/// Live-modifiable `gpu_accuracy` setting (`0` = Normal, `1` = High).
static LIVE_GPU_ACCURACY: AtomicU8 = AtomicU8::new(1);

const fn encode_gpu_accuracy(accuracy: GpuAccuracy) -> u8 {
    match accuracy {
        GpuAccuracy::Normal => 0,
        GpuAccuracy::High => 1,
    }
}

/// Takes the player's settings, before a start's device is made: `UpdateRescalingInfo` (settings.cpp:462-467), and what
/// core.cpp:530 does to the last game's override. They hold for all renderers of the process, as in C++. A few bytes stay for
/// each start whose settings are others than the last one's.
pub fn set_values(settings: &Settings) {
    set_astc_recompression_override(None);
    set_gpu_accuracy(settings.gpu_accuracy);
    let new = Values {
        resolution_info: translate_resolution_info(settings.resolution),
        max_anisotropy: match settings.anisotropy {
            Anisotropy::Automatic => AnisotropyMode::Automatic,
            Anisotropy::Game => AnisotropyMode::Default,
            Anisotropy::X2 => AnisotropyMode::X2,
            Anisotropy::X4 => AnisotropyMode::X4,
            Anisotropy::X8 => AnisotropyMode::X8,
            Anisotropy::X16 => AnisotropyMode::X16,
        },
        astc_recompression: match settings.texture_compression {
            TextureCompression::Uncompressed => AstcRecompression::Uncompressed,
            TextureCompression::Bc1 => AstcRecompression::Bc1,
            TextureCompression::Bc3 => AstcRecompression::Bc3,
        },
        vram_usage_mode: match settings.memory_use {
            MemoryUse::Conservative => VramUsageMode::Conservative,
            MemoryUse::Aggressive => VramUsageMode::Aggressive,
        },
        use_asynchronous_shaders: settings.asynchronous_shaders,
        gpu_accuracy: settings.gpu_accuracy,
        ..DEFAULTS
    };
    if *values != new {
        CURRENT.store(Box::into_raw(Box::new(new)), Ordering::Release);
    }
}

pub fn reactive_flushing() -> bool {
    values.use_reactive_flushing
}

/// Updates `gpu_accuracy` live while a game is running.
pub fn set_gpu_accuracy(accuracy: GpuAccuracy) {
    LIVE_GPU_ACCURACY.store(encode_gpu_accuracy(accuracy), Ordering::Release);
}

/// `Settings::IsGPULevelHigh()`: follows live `gpu_accuracy` (default `High`),
/// with `NX2EMU_GPU_LEVEL_HIGH=0|1` acting as an optional environment override.
#[inline]
pub fn is_gpu_level_high() -> bool {
    static ENV_OVERRIDE: LazyLock<Option<bool>> = LazyLock::new(|| {
        std::env::var("NX2EMU_GPU_LEVEL_HIGH")
            .ok()
            .filter(|value| !value.is_empty())
            .map(|value| !value.starts_with('0'))
    });
    ENV_OVERRIDE.unwrap_or_else(|| LIVE_GPU_ACCURACY.load(Ordering::Relaxed) != 0)
}

/// 0 without an override, else the value plus one.
static ASTC_RECOMPRESSION_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// The ASTC recompression in effect: astc_recompression, unless the renderer picked another one
pub fn get_astc_recompression() -> AstcRecompression {
    match ASTC_RECOMPRESSION_OVERRIDE.load(Ordering::Relaxed) {
        1 => AstcRecompression::Uncompressed,
        2 => AstcRecompression::Bc1,
        3 => AstcRecompression::Bc3,
        _ => values.astc_recompression,
    }
}

pub fn set_astc_recompression_override(recompression: Option<AstcRecompression>) {
    let value = recompression.map_or(0, |value| value as u8 + 1);
    ASTC_RECOMPRESSION_OVERRIDE.store(value, Ordering::Relaxed);
}
