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

/// Marks a Linux mmap region as excluded from core dumps (`MADV_DONTDUMP`), so a multi-gigabyte
/// guest RAM reservation never stalls shutdown or crashes writing a multi-gigabyte core file.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn mark_dontdump(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: `ptr` and `len` describe a live virtual address range mapped by this process.
    // `MADV_DONTDUMP` is purely an advisory kernel flag affecting core-dump inclusion and does
    // not alter memory contents or validity; errors (e.g. unsupported kernel) are harmless.
    let _ = unsafe { libc::madvise(ptr.cast(), len, libc::MADV_DONTDUMP) };
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod dontdump_tests {
    use super::mark_dontdump;

    #[test]
    fn mark_dontdump_handles_null_and_mapped_pages() {
        mark_dontdump(std::ptr::null_mut(), 0);
        mark_dontdump(std::ptr::null_mut(), 4096);
        let len = 4096;
        // SAFETY: Anonymous private mapping of one page, unmapped immediately after testing.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        mark_dontdump(ptr.cast(), len);
        // SAFETY: `ptr` and `len` came directly from the `mmap` call above.
        assert_eq!(unsafe { libc::munmap(ptr, len) }, 0);
    }
}
