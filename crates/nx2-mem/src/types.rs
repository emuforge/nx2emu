//! What both versions share.

use bytemuck::Pod;
use nx2_types::{PAddr, VAddr};

/// What a mapping allows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Permission {
    /// Loads.
    pub read: bool,
    /// Stores.
    pub write: bool,
    /// Instruction fetches.
    pub execute: bool,
}

impl Permission {
    /// Nothing.
    pub const NONE: Self = Self { read: false, write: false, execute: false };
    /// Loads only.
    pub const R: Self = Self { read: true, write: false, execute: false };
    /// Loads and stores.
    pub const RW: Self = Self { read: true, write: true, execute: false };
    /// Loads and instruction fetches.
    pub const RX: Self = Self { read: true, write: false, execute: true };
}

/// What an access wanted to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    /// A load.
    Read,
    /// A store or an exchange.
    Write,
    /// An instruction fetch.
    Execute,
    /// An exchange or exclusive access at an address that is not a multiple of its size.
    Unaligned,
}

/// An access that the address space does not allow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    /// The first address that could not be used.
    pub address: VAddr,
    /// What it was for.
    pub kind: FaultKind,
}

/// A mapping that cannot be made or changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapError {
    /// An address or the size is not a multiple of the page size, or the size is zero.
    Unaligned,
    /// Part of it is outside of the address space or of main memory.
    OutOfRange,
    /// Part of the range is mapped already.
    Occupied,
    /// Part of the range is not mapped.
    NotMapped,
}

/// A stretch of pages that lie one after another in memory and have the same permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// The first address.
    pub start: VAddr,
    /// Bytes.
    pub size: u64,
    /// Where the first page is in main memory.
    pub physical: PAddr,
    /// What is allowed.
    pub permission: Permission,
}

/// A value that can be exchanged in one operation: 1, 2, 4, 8 or 16 bytes.
pub trait Atomic: Pod + PartialEq {}
impl Atomic for u8 {}
impl Atomic for u16 {}
impl Atomic for u32 {}
impl Atomic for u64 {}
impl Atomic for u128 {}

/// Brings back what the graphics card wrote. The renderer implements it.
pub trait ReadBack: Send + Sync {
    /// The guest is about to touch `page`, which was marked with [`Tracker::mark_gpu_written`]. When this returns,
    /// guest memory holds what the card wrote there. It is called on the guest's thread, outside of the tracker's lock.
    fn read_back(&self, page: PAddr);
}
