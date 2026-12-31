//! Calibrated invariant-TSC monotonic counter (`COUNTER_HZ` = 31.25 MHz) for x86-64 hosts.
//!
//! When the processor advertises an invariant TSC (`CPUID 0x8000_0007 EDX[8]`), reading the
//! hardware counter via `rdtsc` and scaling by a precomputed fixed-point multiplier avoids
//! per-read `clock_gettime` vDSO calls on guest `CNTVCT_EL0` / `CNTPCT_EL0` and kernel ticks.
//! On hosts without invariant TSC (or non-x86-64 targets), [`fast_ticks`] returns `None` so
//! callers fall back to `std::time::Instant`.

use std::sync::atomic::{AtomicU64, Ordering};

/// Lock-free calibrated RDTSC state read directly by the x86-64 JIT `ticks` stub.
///
/// Field offsets are part of the JIT ABI (`0`, `8`, `16`, `24`):
/// - `0`: `paused` (`u64::MAX` while running; any other value falls back to [`Clock::ticks`])
/// - `8`: `base_tsc` (raw `rdtsc` baseline)
/// - `16`: `mult` (fixed-point `(COUNTER_HZ << 32) / tsc_hz`)
/// - `24`: `sub_ticks` (ticks to subtract after scaling; borrow falls back to [`Clock::ticks`])
#[repr(C)]
pub struct FastClock {
    /// `u64::MAX` when running, otherwise the paused tick value.
    pub paused: AtomicU64,
    /// Raw `rdtsc` baseline captured during calibration.
    pub base_tsc: AtomicU64,
    /// Fixed-point `(COUNTER_HZ << 32) / tsc_hz` multiplier.
    pub mult: AtomicU64,
    /// Offset ticks (`tsc_start + lost`) subtracted after scaling.
    pub sub_ticks: AtomicU64,
}

impl FastClock {
    /// Creates a paused `FastClock` anchored at `base_tsc`, `mult`, and `sub_ticks`.
    #[must_use]
    pub const fn new_paused(base_tsc: u64, mult: u64, sub_ticks: u64) -> Self {
        Self {
            paused: AtomicU64::new(0),
            base_tsc: AtomicU64::new(base_tsc),
            mult: AtomicU64::new(mult),
            sub_ticks: AtomicU64::new(sub_ticks),
        }
    }

    /// Reads the running guest counter directly via `rdtsc` without touching `LazyLock` or
    /// separate `HostClock` fields. Returns `None` while paused or on non-x86-64 hosts.
    #[inline(always)]
    #[must_use]
    pub fn ticks_if_running(&self) -> Option<u64> {
        #[cfg(target_arch = "x86_64")]
        {
            if self.paused.load(Ordering::Acquire) != u64::MAX {
                return None;
            }
            let base = self.base_tsc.load(Ordering::Relaxed);
            let mult = self.mult.load(Ordering::Relaxed);
            let sub = self.sub_ticks.load(Ordering::Relaxed);
            // SAFETY: `rdtsc` is a baseline x86-64 instruction with no memory side effects.
            let now = unsafe { std::arch::x86_64::_rdtsc() };
            let scaled = ((u128::from(now.saturating_sub(base)) * u128::from(mult)) >> 32) as u64;
            scaled.checked_sub(sub)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            None
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::{__cpuid, _rdtsc};
    use std::sync::LazyLock;
    use std::time::{Duration, Instant};

    use nx2_types::COUNTER_HZ;

    struct TscClock {
        base_tsc: u64,
        /// Fixed-point `(COUNTER_HZ << 32) / tsc_hz`.
        mult: u64,
    }

    static TSC_CLOCK: LazyLock<Option<TscClock>> = LazyLock::new(calibrate);

    #[inline(always)]
    fn read_tsc() -> u64 {
        // SAFETY: `rdtsc` is a baseline x86-64 instruction with no memory side effects.
        unsafe { _rdtsc() }
    }

    fn has_invariant_tsc() -> bool {
        let max_ext = __cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0007 {
            return false;
        }
        let power = __cpuid(0x8000_0007);
        (power.edx & (1 << 8)) != 0
    }

    fn cpuid_tsc_hz() -> Option<u64> {
        let max_basic = __cpuid(0).eax;
        if max_basic < 0x15 {
            return None;
        }
        let leaf15 = __cpuid(0x15);
        if leaf15.eax == 0 || leaf15.ebx == 0 || leaf15.ecx == 0 {
            return None;
        }
        let hz = (u128::from(leaf15.ecx) * u128::from(leaf15.ebx)) / u128::from(leaf15.eax);
        u64::try_from(hz).ok()
    }

    /// Samples `(tsc, instant)` taking the tightest bracket across a few reads to minimize jitter.
    fn tight_pair() -> (u64, Instant) {
        let mut best_span = u64::MAX;
        let mut best = (read_tsc(), Instant::now());
        for _ in 0..8 {
            let t0 = read_tsc();
            let now = Instant::now();
            let t1 = read_tsc();
            let span = t1.wrapping_sub(t0);
            if span < best_span {
                best_span = span;
                best = (t0.wrapping_add(span / 2), now);
            }
        }
        best
    }

    fn calibrate_via_instant() -> Option<u64> {
        let (tsc0, inst0) = tight_pair();
        std::thread::sleep(Duration::from_millis(20));
        let (tsc1, inst1) = tight_pair();
        let dt_ns = inst1.checked_duration_since(inst0)?.as_nanos();
        let dt_tsc = tsc1.checked_sub(tsc0)?;
        if dt_ns < 5_000_000 || dt_tsc == 0 {
            return None;
        }
        let hz = (u128::from(dt_tsc) * 1_000_000_000u128 + dt_ns / 2) / dt_ns;
        u64::try_from(hz).ok()
    }

    fn calibrate() -> Option<TscClock> {
        if !has_invariant_tsc() {
            return None;
        }
        let tsc_hz = cpuid_tsc_hz().or_else(calibrate_via_instant)?;
        // Reject implausible frequencies (< 100 MHz or > 20 GHz).
        if !(100_000_000..=20_000_000_000).contains(&tsc_hz) {
            return None;
        }
        let mult_u128 =
            ((u128::from(COUNTER_HZ) << 32) + u128::from(tsc_hz) / 2) / u128::from(tsc_hz);
        let mult = u64::try_from(mult_u128).ok()?;
        if mult == 0 {
            return None;
        }
        Some(TscClock { base_tsc: read_tsc(), mult })
    }

    #[inline(always)]
    pub fn fast_ticks() -> Option<u64> {
        let clock = TSC_CLOCK.as_ref()?;
        let delta = read_tsc().saturating_sub(clock.base_tsc);
        Some(((u128::from(delta) * u128::from(clock.mult)) >> 32) as u64)
    }

    #[inline(always)]
    pub fn params() -> Option<(u64, u64)> {
        let clock = TSC_CLOCK.as_ref()?;
        Some((clock.base_tsc, clock.mult))
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    #[inline(always)]
    pub fn fast_ticks() -> Option<u64> {
        None
    }

    #[inline(always)]
    pub fn params() -> Option<(u64, u64)> {
        None
    }
}

/// Returns monotonic guest counter ticks (`COUNTER_HZ`) from the calibrated invariant TSC, or
/// `None` if the host does not support an invariant TSC.
#[inline(always)]
#[must_use]
pub fn fast_ticks() -> Option<u64> {
    imp::fast_ticks()
}

/// Returns `(base_tsc, mult)` from the calibrated invariant TSC for [`FastClock`], or `None`.
#[inline(always)]
#[must_use]
pub fn params() -> Option<(u64, u64)> {
    imp::params()
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::fast_ticks;

    #[test]
    fn calibrated_tsc_ticks_are_monotonic_and_track_wall_time() {
        let Some(t0) = fast_ticks() else {
            return;
        };
        let wall0 = Instant::now();
        std::thread::sleep(Duration::from_millis(40));
        let t1 = fast_ticks().expect("tsc stays available");
        let wall_ticks = (wall0.elapsed().as_nanos() >> 5) as u64;
        assert!(t1 >= t0, "tsc ticks moved backwards: {t0} -> {t1}");
        let tsc_dt = t1 - t0;
        let diff = tsc_dt.abs_diff(wall_ticks);
        // Allow 5% tolerance under scheduler load during unit tests.
        assert!(
            diff <= wall_ticks / 20 + 10_000,
            "tsc delta {tsc_dt} diverged from wall ticks {wall_ticks} (diff={diff})"
        );
    }
}
