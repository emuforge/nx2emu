//! All of main memory in one shared mapping of the host, and a table with an entry for each page of the guest.
//!
//! An access looks its page up in the table and then uses main memory's own mapping, which stays for as long as the
//! memory does. So another thread that unmaps or protects the page at that moment cannot make the host fault: the access
//! is done as if it had come before. [`AddressSpace::host_view`] is for generated code, which does fault.

mod host;
mod physical;
mod space;
mod track;

pub use physical::PhysicalMemory;
pub use space::AddressSpace;
pub use track::Tracker;
