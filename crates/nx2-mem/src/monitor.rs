//! Which exclusive accesses are still good.
//!
//! An exclusive store has to fail after another thread has written there, also when that thread wrote the value that was
//! there before. A list without locks relies on it: its head can be taken and put back, with another element behind it.
//!
//! So each 64 bytes of main memory have a version, and an exchange changes it. Many granules share a version. That only
//! makes an exclusive store fail that could have worked, which a program has to expect at any time.
//!
//! **Plain stores do not change the version.** The exclusive store sees them by the value.

use std::hint::spin_loop;
use std::sync::atomic::{AtomicU64, Ordering};

use nx2_types::PAddr;

/// 2 to this many versions.
const BITS: u32 = 16;

/// While a thread exchanges something there. The bits above it are the version.
const HELD: u64 = 1;

/// What an exclusive load saw, for the exclusive store after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    granule: u64,
    version: u64,
}

pub(crate) struct Monitor(Box<[AtomicU64]>);

/// A granule whose version nobody else can change, until this is dropped.
pub(crate) struct Held<'a> {
    entry: &'a AtomicU64,
    version: u64,
    written: bool,
}

impl Held<'_> {
    /// Ends all marks of the granule.
    pub fn written(&mut self) {
        self.written = true;
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        let next = if self.written { self.version.wrapping_add(2) } else { self.version };
        self.entry.store(next, Ordering::Release);
    }
}

impl Monitor {
    pub fn new() -> Self {
        Self((0..1 << BITS).map(|_| AtomicU64::new(0)).collect())
    }

    fn entry(&self, granule: u64) -> &AtomicU64 {
        &self.0[(granule.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - BITS)) as usize]
    }

    /// The version when nobody holds the entry.
    fn version(entry: &AtomicU64) -> u64 {
        let mut turns = 0_u32;
        loop {
            let version = entry.load(Ordering::Acquire);
            if version & HELD == 0 {
                return version;
            }
            turns += 1;
            if turns.is_multiple_of(256) {
                // The one that holds it has lost its host core.
                std::thread::yield_now();
            }
            spin_loop();
        }
    }

    fn take(entry: &AtomicU64, version: u64) -> Option<Held<'_>> {
        entry
            .compare_exchange_weak(version, version | HELD, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
            // Not `then_some`: a guard that is made for nothing would be dropped, and release what another thread holds.
            .then(|| Held { entry, version, written: false })
    }

    /// For an exclusive load: has to come before the value is read.
    pub fn mark(&self, at: PAddr) -> Mark {
        let granule = at.0 / 64;
        Mark { granule, version: Self::version(self.entry(granule)) }
    }

    /// For an exchange.
    pub fn hold(&self, at: PAddr) -> Held<'_> {
        let entry = self.entry(at.0 / 64);
        loop {
            if let Some(held) = Self::take(entry, Self::version(entry)) {
                return held;
            }
        }
    }

    /// For an exclusive store: nothing when somebody has written there since the mark.
    pub fn hold_marked(&self, at: PAddr, mark: Mark) -> Option<Held<'_>> {
        let entry = self.entry(mark.granule);
        while at.0 / 64 == mark.granule && Self::version(entry) == mark.version {
            if let Some(held) = Self::take(entry, mark.version) {
                return Some(held);
            }
        }
        None
    }
}
