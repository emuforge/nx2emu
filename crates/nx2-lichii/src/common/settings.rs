//! `common/settings.h` of Lichii: the values that the texture cache reads, at the desktop's defaults.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AstcRecompression {
    Uncompressed,
    Bc1,
    Bc3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AstcDecodeMode {
    Cpu,
    Gpu,
    CpuAsynchronous,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnisotropyMode {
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
#[derive(Clone, Copy, Debug)]
pub struct Values {
    pub resolution_info: ResolutionScalingInfo,
    pub accelerate_astc: AstcDecodeMode,
    pub max_anisotropy: AnisotropyMode,
    pub barrier_feedback_loops: bool,
    pub fix_bloom_effects: bool,
    pub use_reactive_flushing: bool,
    pub gpu_unswizzle_enabled: bool,
    pub gpu_unswizzle_texture_size: GpuUnswizzleSize,
    pub gpu_unswizzle_stream_size: GpuUnswizzle,
    pub gpu_unswizzle_chunk_size: GpuUnswizzleChunk,
}

/// `Settings::values`
#[allow(non_upper_case_globals)]
pub static values: Values = Values {
    resolution_info: ResolutionScalingInfo {
        up_scale: 1,
        down_shift: 0,
        up_factor: 1.0,
        down_factor: 1.0,
        active: false,
        downscale: false,
    },
    accelerate_astc: AstcDecodeMode::Gpu,
    max_anisotropy: AnisotropyMode::Automatic,
    barrier_feedback_loops: true,
    fix_bloom_effects: false,
    use_reactive_flushing: true,
    gpu_unswizzle_enabled: false,
    gpu_unswizzle_texture_size: GpuUnswizzleSize::Large,
    gpu_unswizzle_stream_size: GpuUnswizzle::Medium,
    gpu_unswizzle_chunk_size: GpuUnswizzleChunk::Medium,
};

pub const fn reactive_flushing() -> bool {
    values.use_reactive_flushing
}

/// `values.astc_recompression`
const ASTC_RECOMPRESSION: AstcRecompression = AstcRecompression::Bc3;

/// 0 without an override, else the value plus one.
static ASTC_RECOMPRESSION_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// The ASTC recompression in effect: astc_recompression, unless the renderer picked another one
pub fn get_astc_recompression() -> AstcRecompression {
    match ASTC_RECOMPRESSION_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => AstcRecompression::Uncompressed,
        2 => AstcRecompression::Bc1,
        3 => AstcRecompression::Bc3,
        _ => ASTC_RECOMPRESSION,
    }
}

pub fn set_astc_recompression_override(recompression: Option<AstcRecompression>) {
    let value = recompression.map_or(0, |value| value as u8 + 1);
    ASTC_RECOMPRESSION_OVERRIDE.store(value, std::sync::atomic::Ordering::Relaxed);
}
