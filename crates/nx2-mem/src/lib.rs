//! Guest memory.
//!
//! [`PhysicalMemory`] is the console's main memory. An [`AddressSpace`] maps parts of it for a process, with
//! permissions. Both are cheap handles: clone them freely, and use them from any thread.
//!
//! **No reference to guest memory is ever given out.** Six guest cores and the graphics processor write it at
//! any moment, so every access is a copy, made of atomic operations. A copy of more than eight bytes can
//! see half of another thread's write, as on the console. [`AddressSpace::compare_exchange`] is one operation.
//! [`AddressSpace::load_exclusive`] and [`AddressSpace::store_exclusive`] are the two halves of an exclusive access.
//!
//! [`Tracker`] tells the renderer which pages the guest wrote, and calls it before the guest reads what only
//! the graphics card has.
//!
//! There are two versions with the same interface. `fast` has all of main memory in one mapping of the host. `slow` is
//! safe code only, for tests and for hosts that `fast` does not know: it needs Linux on x86-64.

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod compare;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod fast;
mod monitor;
// On this host only the tests use it, and not all of it.
#[cfg_attr(all(target_os = "linux", target_arch = "x86_64"), allow(dead_code))]
#[cfg(any(test, not(all(target_os = "linux", target_arch = "x86_64"))))]
mod slow;
#[cfg(test)]
mod tests;
mod types;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use fast::{AddressSpace, PhysicalMemory, Tracker};
pub use monitor::{Mark, Version};
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub use slow::{AddressSpace, PhysicalMemory, Tracker};
pub use types::{Atomic, Fault, FaultKind, MapError, Permission, ReadBack, Region};

/// Plain data that can be copied from and to guest memory.
pub use bytemuck::Pod;
