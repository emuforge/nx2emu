//! Which exclusive accesses are still good.
//!
//! An exclusive store has to fail after another thread has written there, also when that thread wrote the value that was
//! there before. A list without locks relies on it: its head can be taken and put back, with another element behind it.
//!
//! So each 16 bytes of main memory have a version, and an exchange changes it. Those at the same place in their pages share
//! one. That only makes an exclusive store fail that could have worked, which a program has to expect at any time. It is the
//! same version for every address that a page has.
//!
//! **Plain stores do not change the version.** The exclusive store sees them by the value.

use std::hint::spin_loop;
use std::sync::atomic::{AtomicU64, Ordering};

use nx2_types::{PAGE_SIZE, PAddr};

/// What an exclusive load saw, for the exclusive store after it: the version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Mark(u64);

/// A version. Each is in a line of its own, so that cores only wait for each other when they access the same.
///
/// Bit 0 is set while a thread exchanges something there, and the bits above it are the version. Generated code does the
/// same as the functions here:
/// - An exchange sets bit 0, waits when it was set already, does the exchange, and adds 1.
/// - An exclusive load reads the version while bit 0 is not set, and then the value.
/// - An exclusive store sets bit 0 if the version is still the same, and goes on as an exchange.
#[derive(Default)]
#[repr(align(64))]
pub struct Version(pub AtomicU64);

const HELD: u64 = 1;

/// The versions, in the order of the addresses in a page.
pub(crate) struct Monitor(Box<[Version]>);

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
        Self((0..PAGE_SIZE / 16).map(|_| Version::default()).collect())
    }

    #[cfg(any(
        all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")),
        all(target_os = "android", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "aarch64"),
    ))]
    pub fn versions(&self) -> &[Version] {
        &self.0
    }

    fn entry(&self, at: PAddr) -> &AtomicU64 {
        &self.0[(at.page_offset() / 16) as usize].0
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
        Mark(Self::version(self.entry(at)))
    }

    /// For an exchange.
    pub fn hold(&self, at: PAddr) -> Held<'_> {
        let entry = self.entry(at);
        loop {
            if let Some(held) = Self::take(entry, Self::version(entry)) {
                return held;
            }
        }
    }

    /// Holds the one or two 16-byte granules touched by an access from `first` through `last`,
    /// always acquiring in ascending granule-slot order to prevent deadlock.
    pub fn hold_range(&self, first: PAddr, last: PAddr) -> (Held<'_>, Option<Held<'_>>) {
        let a = (first.page_offset() / 16) as usize;
        let b = (last.page_offset() / 16) as usize;
        if a == b {
            return (self.hold(first), None);
        }
        let (lo, hi) = if a < b { (first, last) } else { (last, first) };
        (self.hold(lo), Some(self.hold(hi)))
    }

    /// For an exclusive store at the address of the mark: nothing when somebody has written there since.
    pub fn hold_marked(&self, at: PAddr, mark: Mark) -> Option<Held<'_>> {
        let entry = self.entry(at);
        while Self::version(entry) == mark.0 {
            if let Some(held) = Self::take(entry, mark.0) {
                return Some(held);
            }
        }
        None
    }
}
