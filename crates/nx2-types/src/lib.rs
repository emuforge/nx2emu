//! Addresses, results and identifiers that every part of nx2emu shares. It depends on nothing of ours.
#![forbid(unsafe_code)]

mod addr;
pub mod affinity;
mod id;
mod quick;
mod result;
mod settings;

pub use addr::{GpuVa, PAGE_BITS, PAGE_SIZE, PAddr, VAddr};
pub use id::{Id, Table};
pub use quick::{QuickHasher, QuickMap, QuickSet};
pub use result::ResultCode;
pub use settings::{Anisotropy, GpuAccuracy, MemoryUse, Resolution, Settings, TextureCompression};

/// The rate of the console's system counter (CNTFRQ_EL0), in ticks a second.
pub const COUNTER_HZ: u64 = 31_250_000;

/// A point on one of the graphics host's counters: reached when counter `id` is at least `value`,
/// compared with wrap-around.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fence {
    /// The syncpoint.
    pub id: u32,
    /// The value to wait for.
    pub value: u32,
}

impl Fence {
    /// Whether a syncpoint that is at `current` has reached this fence.
    #[must_use]
    pub const fn reached(self, current: u32) -> bool {
        current.wrapping_sub(self.value) as i32 >= 0
    }
}

/// Where the core takes time from. The host implements it, so that a paused machine stands still.
pub trait Clock: Send + Sync {
    /// Ticks of the console's system counter since it was switched on, at [`COUNTER_HZ`].
    fn ticks(&self) -> u64;
    /// Seconds since 1970, for the console's calendar.
    fn unix_seconds(&self) -> i64;
    /// Optional address of a pinned `nx2_jit::tsc::FastClock` (`#[repr(C)]`) valid for the
    /// lifetime of this `Clock`, allowing the x86-64 JIT to read `CNTPCT_EL0`/`CNTVCT_EL0` inline
    /// via `rdtsc` when running. Returns `0` when unavailable.
    fn fast_clock_addr(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::Fence;

    #[test]
    fn a_fence_is_reached_across_the_counters_wrap() {
        let fence = Fence { id: 1, value: 2 };
        assert!(!fence.reached(u32::MAX));
        assert!(!fence.reached(1));
        assert!(fence.reached(2));
        assert!(fence.reached(3));
    }
}
