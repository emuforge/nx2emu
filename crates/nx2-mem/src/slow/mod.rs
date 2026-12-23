//! Memory in pages on the heap, with a lock for each access. It has no unsafe code: tests compare the fast version with
//! it, and it runs where the fast one is not written yet.

#![forbid(unsafe_code)]

mod physical;
mod space;
mod track;

pub use physical::PhysicalMemory;
pub use space::AddressSpace;
pub use track::Tracker;
