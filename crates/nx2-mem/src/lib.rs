//! Guest memory.
//!
//! [`PhysicalMemory`] is the console's main memory. An [`AddressSpace`] maps parts of it for a process, with
//! permissions. Both are cheap handles: clone them freely, and use them from any thread.
//!
//! **No reference to guest memory is ever given out.** Six guest cores and the graphics processor write it at
//! any moment, so every access is a copy, made of atomic operations. A copy of more than eight bytes can
//! see half of another thread's write, as on the console. [`AddressSpace::compare_exchange`] is one operation.
//!
//! [`Tracker`] tells the renderer which pages the guest wrote, and calls it before the guest reads what only
//! the graphics card has.
//!
//! This version keeps memory in pages on the heap and is slow. The CPU lane replaces the inside with one
//! mapping of the host, and the interface stays.

#![forbid(unsafe_code)]

mod physical;
mod space;
mod track;

pub use physical::PhysicalMemory;
pub use space::{AddressSpace, Atomic, Fault, FaultKind, MapError, Permission, Region};
pub use track::{ReadBack, Tracker};

/// Plain data that can be copied from and to guest memory.
pub use bytemuck::Pod;
