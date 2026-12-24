//! `common/settings.h` and `common/settings.cpp` of Lichii: the settings that the renderer reads.
//!
//! [`set_values`] takes those that a person can choose when a renderer starts, as [`Graphics`]. None of them is `runtime_modifiable`
//! in C++, so a change needs a new start. The others stay at the desktop's defaults.
//!
//! Left out: `ResolutionScaleLockedTo1X` (settings.cpp:451-460), which is for four single games.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::Deref;
use std::sync::atomic::{AtomicPtr, AtomicU8, Ordering};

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

/// `ResolutionSetup`: the size of what is drawn, as a multiple of the game's own width and height.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResolutionSetup {
    Res1_4X,
    Res1_2X,
    Res3_4X,
    #[default]
    Res1X,
    Res5_4X,
    Res3_2X,
    Res2X,
    Res3X,
    Res4X,
    Res5X,
    Res6X,
    Res7X,
    Res8X,
}

/// `TranslateResolutionInfo`
#[must_use]
pub const fn translate_resolution_info(setup: ResolutionSetup) -> ResolutionScalingInfo {
    let (up_scale, down_shift, downscale) = match setup {
        ResolutionSetup::Res1_4X => (1, 2, true),
        ResolutionSetup::Res1_2X => (1, 1, true),
        ResolutionSetup::Res3_4X => (3, 2, true),
        ResolutionSetup::Res1X => (1, 0, false),
        ResolutionSetup::Res5_4X => (5, 2, false),
        ResolutionSetup::Res3_2X => (3, 1, false),
        ResolutionSetup::Res2X => (2, 0, false),
        ResolutionSetup::Res3X => (3, 0, false),
        ResolutionSetup::Res4X => (4, 0, false),
        ResolutionSetup::Res5X => (5, 0, false),
        ResolutionSetup::Res6X => (6, 0, false),
        ResolutionSetup::Res7X => (7, 0, false),
        ResolutionSetup::Res8X => (8, 0, false),
    };
    let unit = 1_u32 << down_shift;
    ResolutionScalingInfo {
        up_scale,
        down_shift,
        up_factor: up_scale as f32 / unit as f32,
        down_factor: unit as f32 / up_scale as f32,
        active: up_scale != 1 || down_shift != 0,
        downscale,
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

/// The values of a setting in the order of C++, each with a name.
macro_rules! names {
    ($setting:ident { $($value:ident = $name:literal),* $(,)? }) => {
        impl $setting {
            pub const ALL: &[Self] = &[$(Self::$value),*];

            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$value => $name),*
                }
            }

            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|value| value.name() == name)
            }
        }
    };
}

names!(ResolutionSetup {
    Res1_4X = "1/4",
    Res1_2X = "1/2",
    Res3_4X = "3/4",
    Res1X = "1",
    Res5_4X = "5/4",
    Res3_2X = "3/2",
    Res2X = "2",
    Res3X = "3",
    Res4X = "4",
    Res5X = "5",
    Res6X = "6",
    Res7X = "7",
    Res8X = "8",
});
names!(AnisotropyMode {
    Automatic = "automatic",
    Default = "default",
    X2 = "2",
    X4 = "4",
    X8 = "8",
    X16 = "16",
});
names!(AstcRecompression { Uncompressed = "uncompressed", Bc1 = "bc1", Bc3 = "bc3" });
names!(VramUsageMode { Conservative = "conservative", Aggressive = "aggressive" });

/// The settings that a person can choose. A start of the renderer takes them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Graphics {
    pub resolution_setup: ResolutionSetup,
    pub max_anisotropy: AnisotropyMode,
    pub astc_recompression: AstcRecompression,
    pub vram_usage_mode: VramUsageMode,
}

/// `Settings::Values`
#[derive(Clone, Copy, Debug)]
pub struct Values {
    pub resolution_info: ResolutionScalingInfo,
    pub accelerate_astc: AstcDecodeMode,
    pub astc_recompression: AstcRecompression,
    pub vram_usage_mode: VramUsageMode,
    pub max_anisotropy: AnisotropyMode,
    pub barrier_feedback_loops: bool,
    pub fix_bloom_effects: bool,
    pub use_reactive_flushing: bool,
    pub gpu_unswizzle_enabled: bool,
    pub gpu_unswizzle_texture_size: GpuUnswizzleSize,
    pub gpu_unswizzle_stream_size: GpuUnswizzle,
    pub gpu_unswizzle_chunk_size: GpuUnswizzleChunk,
}

static DEFAULTS: Values = Values {
    resolution_info: translate_resolution_info(ResolutionSetup::Res1X),
    accelerate_astc: AstcDecodeMode::Gpu,
    astc_recompression: AstcRecompression::Bc3,
    vram_usage_mode: VramUsageMode::Conservative,
    max_anisotropy: AnisotropyMode::Automatic,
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

/// Takes the settings of a start, before its device is made: `UpdateRescalingInfo` (settings.cpp:462-467), and what core.cpp:530
/// does to the last game's override. A few bytes stay for each start whose settings are others than the last one's.
pub fn set_values(graphics: &Graphics) {
    set_astc_recompression_override(None);
    let resolution_info = translate_resolution_info(graphics.resolution_setup);
    let is_same = values.resolution_info == resolution_info
        && values.max_anisotropy == graphics.max_anisotropy
        && values.astc_recompression == graphics.astc_recompression
        && values.vram_usage_mode == graphics.vram_usage_mode;
    if is_same {
        return;
    }
    let new = Box::new(Values {
        resolution_info,
        max_anisotropy: graphics.max_anisotropy,
        astc_recompression: graphics.astc_recompression,
        vram_usage_mode: graphics.vram_usage_mode,
        ..DEFAULTS
    });
    CURRENT.store(Box::into_raw(new), Ordering::Release);
}

pub fn reactive_flushing() -> bool {
    values.use_reactive_flushing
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
