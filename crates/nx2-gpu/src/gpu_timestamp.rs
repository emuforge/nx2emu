//! `video_core/gpu_timestamp.h` (upstream reference): game-agnostic GPU timestamp scaling with
//! [`AmpereAnchor`] and [`ampere_clock_divisor`].
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/// GPU clock scaling mode for timestamp reports (`Settings::GpuClock`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum GpuClock {
    /// Exact hardware clock.
    #[default]
    Standard = 0,
    /// 4x faster intra-frame Ampere timestamps (256x on legacy ticks).
    Boost = 1,
    /// 16x faster intra-frame Ampere timestamps (512x on legacy ticks).
    Overclock = 2,
}

impl GpuClock {
    /// Decodes from the 2-bit tag packed into [`AmpereAnchor`].
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        match bits & 3 {
            1 => Self::Boost,
            2 => Self::Overclock,
            _ => Self::Standard,
        }
    }
}

/// How much faster Boost and Overclock make Switch 2 GPU work look (`AmpereClockDivisor`).
#[must_use]
pub const fn ampere_clock_divisor(clock: GpuClock) -> u64 {
    match clock {
        GpuClock::Boost => 4,
        GpuClock::Overclock => 16,
        GpuClock::Standard => 1,
    }
}

/// The last present's nanosecond timestamp and the GPU clock latched with it, packed into one
/// `u64` so both change atomically: a GPU clock change takes effect at the next present, never
/// mid-frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AmpereAnchor {
    /// Packed `present_ns << 2 | clock`.
    pub bits: u64,
}

impl AmpereAnchor {
    /// Packs `present_ns` and `clock` into one anchor word.
    #[must_use]
    pub const fn at(present_ns: u64, clock: GpuClock) -> Self {
        Self { bits: (present_ns << 2) | (clock as u64) }
    }

    /// Timestamp of the last present in nanoseconds.
    #[must_use]
    pub const fn present_ns(self) -> u64 {
        self.bits >> 2
    }

    /// Clock mode latched at the last present.
    #[must_use]
    pub const fn clock(self) -> GpuClock {
        GpuClock::from_bits(self.bits)
    }
}

/// Computes a GPU report timestamp (`ReadGpuTimestamp`).
///
/// For Ampere (`ampere == true`), titles read report timestamps as nanoseconds and calibrate them
/// against CPU time, so Boost and Overclock shrink only the elapsed time since the last present:
/// GPU durations within a frame look shorter, while a timestamp never runs ahead of the CPU clock
/// and trails it by less than the time since that present. Before the first present the clock is
/// exact. Non-Ampere paths scale raw GPU ticks by `clock`.
#[must_use]
pub const fn read_gpu_timestamp(
    now_ns: u64,
    gpu_ticks: u64,
    ampere: bool,
    clock: GpuClock,
    anchor: AmpereAnchor,
) -> u64 {
    if ampere {
        let present_ns = anchor.present_ns();
        if present_ns == 0 || now_ns <= present_ns {
            return now_ns;
        }
        return present_ns + (now_ns - present_ns) / ampere_clock_divisor(anchor.clock());
    }
    match clock {
        GpuClock::Boost => gpu_ticks / 256,
        GpuClock::Overclock => gpu_ticks / 512,
        GpuClock::Standard => gpu_ticks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ampere_anchor_scales_only_time_since_last_present() {
        let anchor = AmpereAnchor::at(1_000_000, GpuClock::Boost);
        assert_eq!(anchor.present_ns(), 1_000_000);
        assert_eq!(anchor.clock(), GpuClock::Boost);
        // Before first present: exact.
        assert_eq!(
            read_gpu_timestamp(500_000, 0, true, GpuClock::Boost, AmpereAnchor::default()),
            500_000
        );
        // After present: delta scaled by 4.
        assert_eq!(read_gpu_timestamp(1_004_000, 0, true, GpuClock::Standard, anchor), 1_001_000);
        // Overclock scales by 16.
        let oc = AmpereAnchor::at(2_000_000, GpuClock::Overclock);
        assert_eq!(read_gpu_timestamp(2_016_000, 0, true, GpuClock::Overclock, oc), 2_001_000);
    }

    #[test]
    fn legacy_timestamps_scale_gpu_ticks() {
        assert_eq!(
            read_gpu_timestamp(0, 5120, false, GpuClock::Standard, AmpereAnchor::default()),
            5120
        );
        assert_eq!(
            read_gpu_timestamp(0, 5120, false, GpuClock::Boost, AmpereAnchor::default()),
            20
        );
        assert_eq!(
            read_gpu_timestamp(0, 5120, false, GpuClock::Overclock, AmpereAnchor::default()),
            10
        );
    }
}
