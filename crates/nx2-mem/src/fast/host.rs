//! The host's mappings, and the instructions that access guest memory.
//!
//! Guest memory is only touched by the assembly here, by generated code and by the graphics card. Rust never has a
//! reference to it, and so its rules for data races and for atomics of different sizes do not apply. On x86-64 each load
//! is an acquire and each store a release, and one of up to eight bytes that is aligned is never torn.

#[cfg(target_arch = "x86_64")]
use std::arch::asm;
#[cfg(not(target_os = "macos"))]
use std::ffi::c_void;
#[cfg(not(target_os = "macos"))]
use std::fs::File;
use std::marker::PhantomData;
use std::ops::Deref;
#[cfg(not(target_os = "macos"))]
use std::os::fd::{AsRawFd, FromRawFd};
#[cfg(target_arch = "aarch64")]
use std::sync::Mutex;
#[cfg(target_arch = "x86_64")]
use std::sync::atomic::Ordering;
use std::sync::atomic::{AtomicU8, AtomicU64};

use bytemuck::Pod;
#[cfg(target_arch = "x86_64")]
use bytemuck::{bytes_of, cast};

#[cfg(target_arch = "aarch64")]
use super::aarch64;
#[cfg(target_os = "macos")]
use super::macos;
use crate::types::{Atomic, Permission};

/// Cached runtime check for AVX2 support (0 = unknown, 1 = no, 2 = yes).
#[cfg(target_arch = "x86_64")]
static AVX2_STATE: AtomicU8 = AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn detect_avx2() -> bool {
    let supported = is_x86_feature_detected!("avx2");
    AVX2_STATE.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
    supported
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2() -> bool {
    match AVX2_STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => detect_avx2(),
    }
}

fn mmap(at: *mut u8, size: u64, protection: i32, flags: i32, file: i32, offset: u64) -> *mut u8 {
    // SAFETY: the callers pass MAP_FIXED only for addresses inside a range that they have reserved. Any other mapping is
    // new, and touches no memory of the program.
    let base = unsafe {
        libc::mmap(at.cast(), size as usize, protection, flags, file, offset.cast_signed())
    };
    assert!(
        base != libc::MAP_FAILED,
        "the host cannot map {size:#x} bytes: {}",
        std::io::Error::last_os_error()
    );
    #[cfg(not(target_os = "macos"))]
    crate::mark_dontdump(base.cast(), size as usize);
    base.cast()
}

/// Main memory: an OS-backed memory object, mapped once and as a whole.
pub struct Shared {
    base: *mut u8,
    size: u64,
    #[cfg(not(target_os = "macos"))]
    file: File,
    #[cfg(target_os = "macos")]
    alloc_size: u64,
    #[cfg(target_os = "macos")]
    entry: macos::MachPort,
    /// Serializes rare unaligned 2/4/8-byte atomic exchanges that cross a 16-byte granule boundary on AArch64.
    #[cfg(target_arch = "aarch64")]
    cross_granule: Mutex<()>,
}
// SAFETY: the mapping belongs to no thread, and all accesses are by instructions that may race.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

impl Shared {
    #[cfg(not(target_os = "macos"))]
    pub fn new(size: u64) -> Self {
        #[cfg(target_arch = "x86_64")]
        assert!(is_x86_feature_detected!("cmpxchg16b"), "a processor with CMPXCHG16B is needed");
        // SAFETY: the name ends with 0, and the file descriptor is new and owned by nobody else.
        let file = unsafe {
            let file = libc::memfd_create(c"nx2-memory".as_ptr(), libc::MFD_CLOEXEC);
            assert!(file >= 0, "guest memory: {}", std::io::Error::last_os_error());
            File::from_raw_fd(file)
        };
        file.set_len(size).expect("guest memory has its size");
        let protection = libc::PROT_READ | libc::PROT_WRITE;
        let flags = libc::MAP_SHARED | libc::MAP_NORESERVE;
        // An empty mapping is not allowed.
        let base = mmap(std::ptr::null_mut(), size.max(1), protection, flags, file.as_raw_fd(), 0);
        Self {
            base,
            size,
            file,
            #[cfg(target_arch = "aarch64")]
            cross_granule: Mutex::default(),
        }
    }

    #[cfg(target_os = "macos")]
    pub fn new(size: u64) -> Self {
        let alloc_size = size.max(1).next_multiple_of(macos::HOST_PAGE_SIZE);
        let mut entry_size = alloc_size;
        let mut entry: macos::MachPort = macos::MACH_PORT_NULL;
        // SAFETY: creates a new anonymous Mach memory entry of `alloc_size` bytes owned exclusively
        // by this `Shared` instance.
        let kr = unsafe {
            macos::mach_make_memory_entry_64(
                macos::task_self(),
                &mut entry_size,
                0,
                macos::MAP_MEM_NAMED_CREATE | macos::VM_PROT_READ | macos::VM_PROT_WRITE,
                &mut entry,
                macos::MACH_PORT_NULL,
            )
        };
        assert_eq!(
            kr,
            macos::KERN_SUCCESS,
            "guest memory mach_make_memory_entry_64({alloc_size:#x}) failed: kern_return={kr}"
        );
        assert!(entry_size >= alloc_size, "Mach memory entry smaller than requested size");
        let mut base: u64 = 0;
        // SAFETY: maps the newly created memory entry into a fresh RW virtual address range.
        let kr = unsafe {
            macos::mach_vm_map(
                macos::task_self(),
                &mut base,
                alloc_size,
                0,
                macos::VM_FLAGS_ANYWHERE,
                entry,
                0,
                0,
                macos::VM_PROT_READ | macos::VM_PROT_WRITE,
                macos::VM_PROT_READ | macos::VM_PROT_WRITE,
                macos::VM_INHERIT_NONE,
            )
        };
        assert_eq!(
            kr,
            macos::KERN_SUCCESS,
            "guest memory mach_vm_map({alloc_size:#x}) failed: kern_return={kr}"
        );
        Self {
            base: base as *mut u8,
            size,
            alloc_size,
            entry,
            #[cfg(target_arch = "aarch64")]
            cross_granule: Mutex::default(),
        }
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Base host pointer of the single contiguous guest main memory mapping.
    ///
    /// Valid for the lifetime of this mapping. Only for generated code or assembly accesses
    /// (never materialize a Rust slice reference to guest memory).
    #[inline(always)]
    pub fn base(&self) -> *mut u8 {
        self.base
    }

    #[inline(always)]
    fn at(&self, offset: u64, size: usize) -> *mut u8 {
        let inside = offset.checked_add(size as u64).is_some_and(|end| end <= self.size);
        assert!(inside, "{offset:#x} is outside of memory");
        // SAFETY: it was just checked that it is inside of the mapping.
        unsafe { self.base.add(offset as usize) }
    }

    /// Direct host pointer into guest main memory for `[offset .. offset + size]`, or `None` if
    /// out of bounds.
    ///
    /// The pointer stays valid for the lifetime of this mapping. Callers must never materialize a
    /// Rust slice reference (`&[u8]` / `&mut [u8]`) to guest memory because guest CPU threads may
    /// write concurrently; access it only through raw/SIMD/assembly loads.
    #[inline(always)]
    pub fn direct_ptr(&self, offset: u64, size: usize) -> Option<*const u8> {
        offset.checked_add(size as u64).filter(|&end| end <= self.size).map(|_| {
            // SAFETY: `offset + size <= self.size`, so the range lies inside the single mapping.
            unsafe { self.base.add(offset as usize).cast_const() }
        })
    }

    #[inline(always)]
    pub fn load<T: Pod>(&self, offset: u64) -> T {
        let at = self.at(offset, size_of::<T>());
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `at` has `size_of::<T>()` valid bytes of guest memory, and the mapping lives as long as `self`.
        return unsafe { aarch64::load(at) };
        #[cfg(target_arch = "x86_64")]
        {
            let mut value = T::zeroed();
            let out = bytemuck::bytes_of_mut(&mut value);
            // SAFETY: `at` has the bytes that the instruction reads, and the mapping lives as long as `self`.
            unsafe {
                match out.len() {
                    1 => {
                        let v: u8;
                        asm!("mov {v}, [{at}]", v = out(reg_byte) v, at = in(reg) at, options(nostack, preserves_flags));
                        out.copy_from_slice(&v.to_le_bytes());
                    }
                    2 => {
                        let v: u16;
                        asm!("mov {v:x}, [{at}]", v = out(reg) v, at = in(reg) at, options(nostack, preserves_flags));
                        out.copy_from_slice(&v.to_le_bytes());
                    }
                    4 => {
                        let v: u32;
                        asm!("mov {v:e}, [{at}]", v = out(reg) v, at = in(reg) at, options(nostack, preserves_flags));
                        out.copy_from_slice(&v.to_le_bytes());
                    }
                    8 => out.copy_from_slice(&load_word(at).to_le_bytes()),
                    _ => copy_out(at, out),
                }
            }
            value
        }
    }

    #[inline(always)]
    pub fn store<T: Pod>(&self, offset: u64, value: T) {
        let at = self.at(offset, size_of::<T>());
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `at` has `size_of::<T>()` valid bytes of guest memory, and the mapping lives as long as `self`.
        unsafe {
            aarch64::store(at, value);
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `at` has the bytes that the instruction writes, and the mapping lives as long as `self`.
        unsafe {
            match size_of::<T>() {
                1 => {
                    asm!("mov [{at}], {v}", v = in(reg_byte) cast::<T, u8>(value), at = in(reg) at, options(nostack, preserves_flags));
                }
                2 => {
                    asm!("mov [{at}], {v:x}", v = in(reg) cast::<T, u16>(value), at = in(reg) at, options(nostack, preserves_flags));
                }
                4 => {
                    asm!("mov [{at}], {v:e}", v = in(reg) cast::<T, u32>(value), at = in(reg) at, options(nostack, preserves_flags));
                }
                8 => store_word(at, cast(value)),
                _ => copy_in(at, bytes_of(&value)),
            }
        }
    }

    #[inline]
    pub fn copy_out(&self, offset: u64, out: &mut [u8]) {
        let at = self.at(offset, out.len());
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `at` has as many bytes as `out`.
        unsafe {
            aarch64::copy_out(at, out);
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `at` has as many bytes as `out`.
        unsafe {
            copy_out(at, out);
        }
    }

    #[inline]
    pub fn copy_in(&self, offset: u64, data: &[u8]) {
        let at = self.at(offset, data.len());
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `at` has as many bytes as `data`.
        unsafe {
            aarch64::copy_in(at, data);
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `at` has as many bytes as `data`.
        unsafe {
            copy_in(at, data);
        }
    }

    /// Whether these bytes are there.
    #[inline]
    pub fn matches(&self, offset: u64, data: &[u8]) -> bool {
        let at = self.at(offset, data.len());
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `at` has as many bytes as `data`.
        return unsafe { aarch64::matches_guest(at, data) };
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `at` has as many bytes as `data`.
        unsafe {
            matches_guest(at, data)
        }
    }

    /// Whether `size` bytes at `offset` are all zero.
    #[inline]
    pub fn is_zero(&self, offset: u64, size: usize) -> bool {
        let at = self.at(offset, size);
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `at` has `size` valid bytes of guest memory.
        return unsafe {
            let mut buf = [0u8; 4096];
            let mut done = 0;
            while done < size {
                let chunk = (size - done).min(buf.len());
                aarch64::copy_out(at.add(done), &mut buf[..chunk]);
                if buf[..chunk].iter().any(|&b| b != 0) {
                    return false;
                }
                done += chunk;
            }
            true
        };
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `at` has `size` valid bytes of guest memory.
        unsafe {
            is_zero_guest(at, size)
        }
    }

    /// Writes `data` only if guest memory does not already hold it. Returns `true` if modified.
    #[inline]
    pub fn copy_in_if_changed(&self, offset: u64, data: &[u8]) -> bool {
        let at = self.at(offset, data.len());
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `at` has as many bytes as `data`.
        return unsafe {
            if aarch64::matches_guest(at, data) {
                false
            } else {
                aarch64::copy_in(at, data);
                true
            }
        };
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `at` has as many bytes as `data`.
        unsafe {
            copy_in_if_changed(at, data)
        }
    }

    pub fn fill(&self, offset: u64, size: u64, byte: u8) {
        let len = usize::try_from(size).expect("a size of the host");
        let at = self.at(offset, len);
        #[cfg(target_arch = "aarch64")]
        // SAFETY: there are `len` valid bytes of guest memory at `at`.
        unsafe {
            aarch64::fill(at, len, byte);
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: there are `size` bytes at `at`, and the direction flag is clear, as it always is between functions.
        unsafe {
            asm!("rep stosb", inout("rcx") size => _, inout("rdi") at => _, in("al") byte, options(nostack, preserves_flags));
        }
    }

    /// Gives whole pages back to the host. They read as zero.
    pub fn discard(&self, offset: u64, size: u64) {
        #[cfg(target_os = "macos")]
        {
            // macOS does not guarantee immediate zeroing via `madvise(MADV_FREE)`, and guest
            // pages (4 KiB) are smaller than host pages (16 KiB). Zero directly in place so all
            // view aliases immediately observe exact 4 KiB-granularity zeros.
            self.fill(offset, size, 0);
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.at(offset, usize::try_from(size).expect("a size of the host"));
            let mode = libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE;
            let (offset, size) = (offset.cast_signed(), size.cast_signed());
            // SAFETY: it only changes what is in the file, which is guest memory.
            let error = unsafe { libc::fallocate(self.file.as_raw_fd(), mode, offset, size) };
            assert_eq!(error, 0, "guest memory: {}", std::io::Error::last_os_error());
        }
    }

    /// Writes `new` if there is `expected`, as one operation against every other access, and returns what was there.
    #[inline(always)]
    pub fn compare_exchange<T: Atomic>(&self, offset: u64, expected: T, new: T) -> T {
        let at = self.at(offset, size_of::<T>());
        assert!(size_of::<T>() <= 8 || offset.is_multiple_of(16), "a 16-byte aligned address");
        #[cfg(target_arch = "aarch64")]
        {
            let _ = at;
            // SAFETY: `self.at` verified `offset + size_of::<T>() <= self.size`, and `self.base`
            // points to `self.size` bytes of live guest main memory.
            unsafe {
                aarch64::compare_exchange(
                    self.base,
                    self.size,
                    offset,
                    expected,
                    new,
                    &self.cross_granule,
                )
            }
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `at` has the bytes that the instruction exchanges. x86-64 `lock cmpxchg` supports unaligned
        // 1/2/4/8-byte addresses (ARMv8.4-A FEAT_LSE2), and for 16 bytes `at` is 16-byte aligned as required by
        // `lock cmpxchg16b`. RBX cannot be named as an operand, so it is swapped with a register that can, and swapped back.
        unsafe {
            match size_of::<T>() {
                1 => {
                    let mut found: u8 = cast(expected);
                    asm!("lock cmpxchg [{at}], {new}", at = in(reg) at, new = in(reg_byte) cast::<T, u8>(new), inout("al") found, options(nostack));
                    cast(found)
                }
                2 => {
                    let mut found: u16 = cast(expected);
                    asm!("lock cmpxchg [{at}], {new:x}", at = in(reg) at, new = in(reg) cast::<T, u16>(new), inout("ax") found, options(nostack));
                    cast(found)
                }
                4 => {
                    let mut found: u32 = cast(expected);
                    asm!("lock cmpxchg [{at}], {new:e}", at = in(reg) at, new = in(reg) cast::<T, u32>(new), inout("eax") found, options(nostack));
                    cast(found)
                }
                8 => {
                    let mut found: u64 = cast(expected);
                    asm!("lock cmpxchg [{at}], {new}", at = in(reg) at, new = in(reg) cast::<T, u64>(new), inout("rax") found, options(nostack));
                    cast(found)
                }
                _ => {
                    let [mut low, mut high]: [u64; 2] = cast(expected);
                    let [new_low, new_high]: [u64; 2] = cast(new);
                    asm!(
                        "xchg {new_low}, rbx",
                        "lock cmpxchg16b [rdi]",
                        "mov rbx, {new_low}",
                        new_low = inout(reg) new_low => _, in("rdi") at, in("rcx") new_high,
                        inout("rax") low, inout("rdx") high, options(nostack),
                    );
                    cast([low, high])
                }
            }
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        #[cfg(not(target_os = "macos"))]
        // SAFETY: nobody else has the address: views map the file on their own.
        unsafe {
            libc::munmap(self.base.cast(), self.size.max(1) as usize);
        }
        #[cfg(target_os = "macos")]
        // SAFETY: `self.base` and `self.entry` were created in `Shared::new` and owned solely by `self`.
        unsafe {
            let task = macos::task_self();
            let _ = macos::mach_vm_deallocate(task, self.base as u64, self.alloc_size);
            let _ = macos::mach_port_deallocate(task, self.entry);
        }
    }
}

/// # Safety
/// `at` has eight bytes of guest memory.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_word(at: *const u8) -> u64 {
    let value;
    // SAFETY: the caller's.
    unsafe {
        asm!("mov {v}, [{at}]", v = out(reg) value, at = in(reg) at, options(nostack, preserves_flags));
    }
    value
}

/// # Safety
/// `at` has eight bytes of guest memory.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn store_word(at: *mut u8, value: u64) {
    // SAFETY: the caller's.
    unsafe {
        asm!("mov [{at}], {v}", v = in(reg) value, at = in(reg) at, options(nostack, preserves_flags));
    }
}

/// How many bytes come before `at` is a multiple of eight, and how many whole words follow.
#[cfg(target_arch = "x86_64")]
fn parts(at: *const u8, size: usize) -> (usize, usize) {
    let head = ((at as usize).wrapping_neg() % 8).min(size);
    (head, (size - head) / 8)
}

/// Copies less than eight bytes where `guest_align_ptr` is the guest-memory side whose alignment
/// must be preserved so no aligned 4- or 8-byte guest word is torn.
///
/// # Safety
/// `count` bytes can be read at `from` and written at `to`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_part_aligned(
    mut from: *const u8,
    mut to: *mut u8,
    mut count: usize,
    mut guest_addr: usize,
) {
    if count == 0 {
        return;
    }
    if count >= 4 && guest_addr & 3 == 0 {
        // SAFETY: `count >= 4` and the guest address is 4-byte aligned, so a 32-bit move never
        // crosses an 8-byte guest word boundary.
        unsafe {
            asm!("mov {v:e}, [{from}]", "mov [{to}], {v:e}", v = out(reg) _, from = in(reg) from, to = in(reg) to, options(nostack, preserves_flags));
            from = from.add(4);
            to = to.add(4);
        }
        guest_addr += 4;
        count -= 4;
        if count == 0 {
            return;
        }
    }
    if count >= 2 && guest_addr & 1 == 0 {
        // SAFETY: `count >= 2` and the guest address is 2-byte aligned.
        unsafe {
            asm!("mov {v:x}, [{from}]", "mov [{to}], {v:x}", v = out(reg) _, from = in(reg) from, to = in(reg) to, options(nostack, preserves_flags));
            from = from.add(2);
            to = to.add(2);
        }
        count -= 2;
        if count == 0 {
            return;
        }
    }
    // SAFETY: the caller's.
    unsafe { copy_bytes(from, to, count) }
}

/// Copies less than eight bytes out of guest memory.
///
/// # Safety
/// `count` bytes can be read at `from` (guest) and written at `to` (host).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_part(from: *const u8, to: *mut u8, count: usize) {
    // SAFETY: caller's guarantee.
    unsafe { copy_part_aligned(from, to, count, from as usize) }
}

/// Copies less than eight bytes into guest memory.
///
/// # Safety
/// `count` bytes can be read at `from` (host) and written at `to` (guest).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_part_to_guest(from: *const u8, to: *mut u8, count: usize) {
    // SAFETY: caller's guarantee.
    unsafe { copy_part_aligned(from, to, count, to as usize) }
}

/// Fast zero-prologue AVX2 copy when `from` is 32-byte aligned and `len` is a non-zero multiple
/// of 32 bytes (the common case for 256-byte-aligned Maxwell constant buffers).
///
/// # Safety
/// `from` is 32-byte aligned in guest memory, `len` is a multiple of 32, `len` bytes are valid at
/// `from` and `to`, and the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_aligned32_from_guest_avx2(mut from: *const u8, mut to: *mut u8, mut len: usize) {
    while len >= 256 {
        // SAFETY: `from` is 32-byte aligned and `len >= 256`. Aligned 32-byte AVX2 loads preserve
        // 8-byte atomicity on every aligned 64-bit word on x86-64 WB memory.
        unsafe {
            asm!(
                "vmovdqa {a}, [{from}]",
                "vmovdqa {b}, [{from} + 32]",
                "vmovdqa {c}, [{from} + 64]",
                "vmovdqa {d}, [{from} + 96]",
                "vmovdqa {e}, [{from} + 128]",
                "vmovdqa {f}, [{from} + 160]",
                "vmovdqa {g}, [{from} + 192]",
                "vmovdqa {h}, [{from} + 224]",
                "vmovdqu [{to}], {a}",
                "vmovdqu [{to} + 32], {b}",
                "vmovdqu [{to} + 64], {c}",
                "vmovdqu [{to} + 96], {d}",
                "vmovdqu [{to} + 128], {e}",
                "vmovdqu [{to} + 160], {f}",
                "vmovdqu [{to} + 192], {g}",
                "vmovdqu [{to} + 224], {h}",
                a = out(ymm_reg) _,
                b = out(ymm_reg) _,
                c = out(ymm_reg) _,
                d = out(ymm_reg) _,
                e = out(ymm_reg) _,
                f = out(ymm_reg) _,
                g = out(ymm_reg) _,
                h = out(ymm_reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(256);
            to = to.add(256);
        }
        len -= 256;
    }
    while len >= 128 {
        // SAFETY: `from` is 32-byte aligned and `len >= 128`. Aligned 32-byte AVX2 loads preserve
        // 8-byte atomicity on every aligned 64-bit word on x86-64 WB memory.
        unsafe {
            asm!(
                "vmovdqa {a}, [{from}]",
                "vmovdqa {b}, [{from} + 32]",
                "vmovdqa {c}, [{from} + 64]",
                "vmovdqa {d}, [{from} + 96]",
                "vmovdqu [{to}], {a}",
                "vmovdqu [{to} + 32], {b}",
                "vmovdqu [{to} + 64], {c}",
                "vmovdqu [{to} + 96], {d}",
                a = out(ymm_reg) _,
                b = out(ymm_reg) _,
                c = out(ymm_reg) _,
                d = out(ymm_reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(128);
            to = to.add(128);
        }
        len -= 128;
    }
    while len >= 32 {
        // SAFETY: `from` is 32-byte aligned and `len >= 32`.
        unsafe {
            asm!(
                "vmovdqa {a}, [{from}]",
                "vmovdqu [{to}], {a}",
                a = out(ymm_reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(32);
            to = to.add(32);
        }
        len -= 32;
    }
    // SAFETY: clear upper YMM state before returning to legacy SSE callers.
    unsafe { asm!("vzeroupper", options(nostack, preserves_flags)) };
}

/// Fast zero-prologue AVX2 copy into guest memory when `to` is 32-byte aligned and `len` is a
/// non-zero multiple of 32 bytes (the common case for 256-byte-aligned Maxwell constant buffers).
///
/// # Safety
/// `to` is 32-byte aligned in guest memory, `len` is a multiple of 32, `len` bytes are valid at
/// `from` and `to`, and the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_aligned32_to_guest_avx2(mut from: *const u8, mut to: *mut u8, mut len: usize) {
    while len >= 128 {
        // SAFETY: `to` is 32-byte aligned and `len >= 128`. Aligned 32-byte AVX2 stores preserve
        // 8-byte atomicity on every aligned 64-bit word on x86-64 WB memory.
        unsafe {
            asm!(
                "vmovdqu {a}, [{from}]",
                "vmovdqu {b}, [{from} + 32]",
                "vmovdqu {c}, [{from} + 64]",
                "vmovdqu {d}, [{from} + 96]",
                "vmovdqa [{to}], {a}",
                "vmovdqa [{to} + 32], {b}",
                "vmovdqa [{to} + 64], {c}",
                "vmovdqa [{to} + 96], {d}",
                a = out(ymm_reg) _,
                b = out(ymm_reg) _,
                c = out(ymm_reg) _,
                d = out(ymm_reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(128);
            to = to.add(128);
        }
        len -= 128;
    }
    while len >= 32 {
        // SAFETY: `to` is 32-byte aligned and `len >= 32`.
        unsafe {
            asm!(
                "vmovdqu {a}, [{from}]",
                "vmovdqa [{to}], {a}",
                a = out(ymm_reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(32);
            to = to.add(32);
        }
        len -= 32;
    }
    // SAFETY: clear upper YMM state before returning to legacy SSE callers.
    unsafe { asm!("vzeroupper", options(nostack, preserves_flags)) };
}

/// Copies `< 32` bytes out of guest memory without AVX2/SSE loop setup overhead.
///
/// # Safety
/// `at` and `to` each have `len` valid bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn copy_out_small(at: *const u8, to: *mut u8, len: usize) {
    let (head, words) = parts(at, len);
    // SAFETY: `head + 8 * words <= len`, and `at.add(head)` is 8-byte aligned.
    unsafe {
        if head != 0 {
            copy_part(at, to, head);
        }
        let mut from_w = at.add(head);
        let mut to_w = to.add(head);
        for _ in 0..words {
            asm!(
                "mov {v}, [{from}]",
                "mov [{to}], {v}",
                v = out(reg) _,
                from = in(reg) from_w,
                to = in(reg) to_w,
                options(nostack, preserves_flags)
            );
            from_w = from_w.add(8);
            to_w = to_w.add(8);
        }
        let done = head + 8 * words;
        if done < len {
            copy_part(at.add(done), to.add(done), len - done);
        }
    }
}

/// Copies `< 32` bytes into guest memory without AVX2/SSE loop setup overhead.
///
/// # Safety
/// `from` and `at` each have `len` valid bytes.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn copy_in_small(from: *const u8, at: *mut u8, len: usize) {
    let (head, words) = parts(at, len);
    // SAFETY: `head + 8 * words <= len`, and `at.add(head)` is 8-byte aligned.
    unsafe {
        if head != 0 {
            copy_part_to_guest(from, at, head);
        }
        let mut from_w = from.add(head);
        let mut to_w = at.add(head);
        for _ in 0..words {
            asm!(
                "mov {v}, [{from}]",
                "mov [{to}], {v}",
                v = out(reg) _,
                from = in(reg) from_w,
                to = in(reg) to_w,
                options(nostack, preserves_flags)
            );
            from_w = from_w.add(8);
            to_w = to_w.add(8);
        }
        let done = head + 8 * words;
        if done < len {
            copy_part_to_guest(from.add(done), at.add(done), len - done);
        }
    }
}

/// Copies words that are aligned in guest memory, so that none of them is torn, and what is around them.
///
/// # Safety
/// `at` has as many bytes of guest memory as `out`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn copy_out(at: *const u8, out: &mut [u8]) {
    let len = out.len();
    let to = out.as_mut_ptr();
    match len {
        0 => return,
        4 if (at as usize) & 3 == 0 => {
            // SAFETY: `at` is 4-byte aligned and `out` has 4 bytes.
            unsafe {
                asm!("mov {v:e}, [{at}]", "mov [{to}], {v:e}", v = out(reg) _, at = in(reg) at, to = in(reg) to, options(nostack, preserves_flags));
            }
            return;
        }
        8 if (at as usize) & 7 == 0 => {
            // SAFETY: `at` is 8-byte aligned and `out` has 8 bytes.
            unsafe {
                asm!("mov {v}, [{at}]", "mov [{to}], {v}", v = out(reg) _, at = in(reg) at, to = in(reg) to, options(nostack, preserves_flags));
            }
            return;
        }
        16 if (at as usize) & 15 == 0 => {
            // SAFETY: `at` is 16-byte aligned and `out` has 16 bytes.
            unsafe {
                asm!("movdqa {a}, [{at}]", "movdqu [{to}], {a}", a = out(xmm_reg) _, at = in(reg) at, to = in(reg) to, options(nostack, preserves_flags));
            }
            return;
        }
        _ if len < 32 => {
            // SAFETY: `at` and `to` each have `len` bytes.
            unsafe { copy_out_small(at, to, len) };
            return;
        }
        _ => {}
    }
    if has_avx2() {
        if ((at as usize) | len) & 31 == 0 {
            // SAFETY: `at` is 32-byte aligned, `len` is a multiple of 32, and AVX2 is supported.
            unsafe { copy_aligned32_from_guest_avx2(at, to, len) };
            return;
        }
        let align_head = (32 - (at as usize & 31)) & 31;
        if len >= align_head + 32 {
            let body = (len - align_head) & !31;
            let tail_off = align_head + body;
            // SAFETY: `align_head` + `body` + tail == `len`; `at.add(align_head)` is 32-byte
            // aligned and `body` is a positive multiple of 32 bytes.
            unsafe {
                if align_head != 0 {
                    copy_out_small(at, to, align_head);
                }
                copy_aligned32_from_guest_avx2(at.add(align_head), to.add(align_head), body);
                if tail_off < len {
                    copy_out_small(at.add(tail_off), to.add(tail_off), len - tail_off);
                }
            }
            return;
        }
    }
    // SAFETY: caller's guarantee.
    unsafe { copy_out_general(at, out) }
}

/// General unaligned/small fallback for [`copy_out`].
///
/// # Safety
/// `at` has as many bytes of guest memory as `out`.
#[cfg(target_arch = "x86_64")]
unsafe fn copy_out_general(at: *const u8, out: &mut [u8]) {
    let (head, words) = parts(at, out.len());
    let to = out.as_mut_ptr();
    // SAFETY: the three parts are inside of both, one after another. The direction flag is clear.
    unsafe {
        copy_part(at, to, head);
        copy_words_from_guest(at.add(head), to.add(head), words);
        let done = head + 8 * words;
        copy_part(at.add(done), to.add(done), out.len() - done);
    }
}

/// The other way round.
///
/// # Safety
/// `at` has as many bytes of guest memory as `data`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn copy_in(at: *mut u8, data: &[u8]) {
    let len = data.len();
    let from = data.as_ptr();
    match len {
        0 => return,
        4 if (at as usize) & 3 == 0 => {
            // SAFETY: `at` is 4-byte aligned and `data` has 4 bytes.
            unsafe {
                asm!("mov {v:e}, [{from}]", "mov [{at}], {v:e}", v = out(reg) _, from = in(reg) from, at = in(reg) at, options(nostack, preserves_flags));
            }
            return;
        }
        8 if (at as usize) & 7 == 0 => {
            // SAFETY: `at` is 8-byte aligned and `data` has 8 bytes.
            unsafe {
                asm!("mov {v}, [{from}]", "mov [{at}], {v}", v = out(reg) _, from = in(reg) from, at = in(reg) at, options(nostack, preserves_flags));
            }
            return;
        }
        16 if (at as usize) & 15 == 0 => {
            // SAFETY: `at` is 16-byte aligned and `data` has 16 bytes.
            unsafe {
                asm!("movdqu {a}, [{from}]", "movdqa [{at}], {a}", a = out(xmm_reg) _, from = in(reg) from, at = in(reg) at, options(nostack, preserves_flags));
            }
            return;
        }
        _ if len < 32 => {
            // SAFETY: `from` and `at` each have `len` bytes.
            unsafe { copy_in_small(from, at, len) };
            return;
        }
        _ => {}
    }
    if has_avx2() {
        if ((at as usize) | len) & 31 == 0 {
            // SAFETY: `at` is 32-byte aligned, `len` is a multiple of 32, and AVX2 is supported.
            unsafe { copy_aligned32_to_guest_avx2(from, at, len) };
            return;
        }
        let align_head = (32 - (at as usize & 31)) & 31;
        if len >= align_head + 32 {
            let body = (len - align_head) & !31;
            let tail_off = align_head + body;
            // SAFETY: `align_head` + `body` + tail == `len`; `at.add(align_head)` is 32-byte
            // aligned and `body` is a positive multiple of 32 bytes.
            unsafe {
                if align_head != 0 {
                    copy_in_small(from, at, align_head);
                }
                copy_aligned32_to_guest_avx2(from.add(align_head), at.add(align_head), body);
                if tail_off < len {
                    copy_in_small(from.add(tail_off), at.add(tail_off), len - tail_off);
                }
            }
            return;
        }
    }
    // SAFETY: caller's guarantee.
    unsafe { copy_in_general(at, data) }
}

/// General unaligned/small fallback for [`copy_in`].
///
/// # Safety
/// `at` has as many bytes of guest memory as `data`.
#[cfg(target_arch = "x86_64")]
unsafe fn copy_in_general(at: *mut u8, data: &[u8]) {
    let (head, words) = parts(at, data.len());
    let from = data.as_ptr();
    // SAFETY: the three parts are inside of both, one after another. The direction flag is clear.
    unsafe {
        copy_part_to_guest(from, at, head);
        copy_words_to_guest(from.add(head), at.add(head), words);
        let done = head + 8 * words;
        copy_part_to_guest(from.add(done), at.add(done), data.len() - done);
    }
}

/// # Safety
/// `count` bytes can be read at `from` and written at `to`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_bytes(from: *const u8, to: *mut u8, count: usize) {
    for n in 0..count {
        // SAFETY: the caller's.
        unsafe {
            asm!("mov {v}, [{from}]", "mov [{to}], {v}", v = out(reg_byte) _, from = in(reg) from.add(n), to = in(reg) to.add(n), options(nostack, preserves_flags));
        }
    }
}

/// Compares up to 15 bytes between guest memory at `at` and host bytes at `data`.
///
/// # Safety
/// `count < 16` and `count` bytes can be read at `at` and `data`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn matches_small(mut at: *const u8, mut data: *const u8, mut count: usize) -> bool {
    if count >= 8 {
        // SAFETY: `count >= 8`, so 8 bytes are readable at `at`.
        let g = unsafe { load_word(at) };
        // SAFETY: `count >= 8`, so 8 bytes are readable at `data`.
        let h = unsafe { data.cast::<u64>().read_unaligned() };
        if g != h {
            return false;
        }
        // SAFETY: advancing by 8 stays within `count`.
        unsafe {
            at = at.add(8);
            data = data.add(8);
        }
        count -= 8;
    }
    if count == 0 {
        return true;
    }
    let mut tmp = [0u8; 8];
    // SAFETY: `count < 8`, so `tmp` has room and `at` has `count` bytes.
    unsafe { copy_part(at, tmp.as_mut_ptr(), count) };
    // SAFETY: `data` has `count` readable host bytes.
    let rhs = unsafe { std::slice::from_raw_parts(data, count) };
    tmp[..count] == *rhs
}

/// Compares `rem` bytes starting at 16-byte-aligned guest pointer `g` using AVX2.
///
/// # Safety
/// `g` is 16-byte aligned in guest memory, `rem` bytes are readable at `g` and `h`, and the CPU
/// supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matches_aligned_avx2(mut g: *const u8, mut h: *const u8, mut rem: usize) -> bool {
    if (g as usize) & 16 != 0 && rem >= 16 {
        let mask: u32;
        // SAFETY: `g` is 16-byte aligned and `rem >= 16`.
        unsafe {
            asm!(
                "vmovdqa {a}, [{g}]",
                "vmovdqu {b}, [{h}]",
                "vpcmpeqb {a}, {a}, {b}",
                "vpmovmskb {mask:e}, {a}",
                a = out(xmm_reg) _,
                b = out(xmm_reg) _,
                mask = out(reg) mask,
                g = in(reg) g,
                h = in(reg) h,
                options(nostack, preserves_flags)
            );
            g = g.add(16);
            h = h.add(16);
        }
        if mask != 0xffff {
            return false;
        }
        rem -= 16;
    }
    while rem >= 64 {
        let mask: u32;
        // SAFETY: `g` is 32-byte aligned in guest memory and `rem >= 64`. Aligned 32-byte AVX2
        // loads preserve 8-byte atomicity on every aligned 64-bit word on x86-64 WB memory.
        unsafe {
            asm!(
                "vmovdqa {a}, [{g}]",
                "vmovdqu {c}, [{h}]",
                "vpcmpeqb {a}, {a}, {c}",
                "vmovdqa {b}, [{g} + 32]",
                "vmovdqu {d}, [{h} + 32]",
                "vpcmpeqb {b}, {b}, {d}",
                "vpand {a}, {a}, {b}",
                "vpmovmskb {mask:e}, {a}",
                a = out(ymm_reg) _,
                b = out(ymm_reg) _,
                c = out(ymm_reg) _,
                d = out(ymm_reg) _,
                mask = out(reg) mask,
                g = in(reg) g,
                h = in(reg) h,
                options(nostack, preserves_flags)
            );
            g = g.add(64);
            h = h.add(64);
        }
        if mask != u32::MAX {
            return false;
        }
        rem -= 64;
    }
    if rem >= 32 {
        let mask: u32;
        // SAFETY: `g` is 32-byte aligned and `rem >= 32`.
        unsafe {
            asm!(
                "vmovdqa {a}, [{g}]",
                "vmovdqu {b}, [{h}]",
                "vpcmpeqb {a}, {a}, {b}",
                "vpmovmskb {mask:e}, {a}",
                a = out(ymm_reg) _,
                b = out(ymm_reg) _,
                mask = out(reg) mask,
                g = in(reg) g,
                h = in(reg) h,
                options(nostack, preserves_flags)
            );
            g = g.add(32);
            h = h.add(32);
        }
        if mask != u32::MAX {
            return false;
        }
        rem -= 32;
    }
    if rem >= 16 {
        let mask: u32;
        // SAFETY: `g` is 16-byte aligned and `rem >= 16`.
        unsafe {
            asm!(
                "vmovdqa {a}, [{g}]",
                "vmovdqu {b}, [{h}]",
                "vpcmpeqb {a}, {a}, {b}",
                "vpmovmskb {mask:e}, {a}",
                a = out(xmm_reg) _,
                b = out(xmm_reg) _,
                mask = out(reg) mask,
                g = in(reg) g,
                h = in(reg) h,
                options(nostack, preserves_flags)
            );
            g = g.add(16);
            h = h.add(16);
        }
        if mask != 0xffff {
            return false;
        }
        rem -= 16;
    }
    // SAFETY: `rem < 16` bytes remain readable at `g` and `h`.
    unsafe { matches_small(g, h, rem) }
}

/// Checks whether up to 15 bytes of guest memory at `at` are all zero.
///
/// # Safety
/// `count < 16` and `count` bytes can be read at `at`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn is_zero_small(mut at: *const u8, mut count: usize) -> bool {
    if count >= 8 {
        // SAFETY: `count >= 8`, so 8 bytes are readable at `at`.
        if unsafe { load_word(at) } != 0 {
            return false;
        }
        // SAFETY: advancing by 8 stays within `count`.
        unsafe {
            at = at.add(8);
        }
        count -= 8;
    }
    if count == 0 {
        return true;
    }
    let mut tmp = [0u8; 8];
    // SAFETY: `count < 8`, so `tmp` has room and `at` has `count` bytes.
    unsafe { copy_part(at, tmp.as_mut_ptr(), count) };
    tmp[..count].iter().all(|&b| b == 0)
}

/// Checks whether `rem` bytes starting at 16-byte-aligned guest pointer `g` are all zero using AVX2.
///
/// # Safety
/// `g` is 16-byte aligned in guest memory, `rem` bytes are readable at `g`, and the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_zero_aligned_avx2(mut g: *const u8, mut rem: usize) -> bool {
    if (g as usize) & 16 != 0 && rem >= 16 {
        let nz: u8;
        // SAFETY: `g` is 16-byte aligned and `rem >= 16`.
        unsafe {
            asm!(
                "vmovdqa {a}, [{g}]",
                "vptest {a}, {a}",
                "setne {nz}",
                a = out(xmm_reg) _,
                nz = out(reg_byte) nz,
                g = in(reg) g,
                options(nostack)
            );
            g = g.add(16);
        }
        if nz != 0 {
            return false;
        }
        rem -= 16;
    }
    while rem >= 128 {
        let nz: u8;
        // SAFETY: `g` is 32-byte aligned in guest memory and `rem >= 128`.
        unsafe {
            asm!(
                "vmovdqa {a}, [{g}]",
                "vmovdqa {b}, [{g} + 32]",
                "vpor {a}, {a}, {b}",
                "vmovdqa {c}, [{g} + 64]",
                "vmovdqa {d}, [{g} + 96]",
                "vpor {c}, {c}, {d}",
                "vpor {a}, {a}, {c}",
                "vptest {a}, {a}",
                "setne {nz}",
                a = out(ymm_reg) _,
                b = out(ymm_reg) _,
                c = out(ymm_reg) _,
                d = out(ymm_reg) _,
                nz = out(reg_byte) nz,
                g = in(reg) g,
                options(nostack)
            );
            g = g.add(128);
        }
        if nz != 0 {
            // SAFETY: clear upper YMM state before returning to legacy SSE callers.
            unsafe { asm!("vzeroupper", options(nostack, preserves_flags)) };
            return false;
        }
        rem -= 128;
    }
    while rem >= 32 {
        let nz: u8;
        // SAFETY: `g` is 32-byte aligned and `rem >= 32`.
        unsafe {
            asm!(
                "vmovdqa {a}, [{g}]",
                "vptest {a}, {a}",
                "setne {nz}",
                a = out(ymm_reg) _,
                nz = out(reg_byte) nz,
                g = in(reg) g,
                options(nostack)
            );
            g = g.add(32);
        }
        if nz != 0 {
            // SAFETY: clear upper YMM state before returning to legacy SSE callers.
            unsafe { asm!("vzeroupper", options(nostack, preserves_flags)) };
            return false;
        }
        rem -= 32;
    }
    // SAFETY: clear upper YMM state before returning to legacy SSE callers.
    unsafe { asm!("vzeroupper", options(nostack, preserves_flags)) };
    while rem >= 16 {
        let mask: u32;
        // SAFETY: `g` is 16-byte aligned and `rem >= 16`.
        unsafe {
            asm!(
                "pxor {z}, {z}",
                "movdqa {a}, [{g}]",
                "pcmpeqb {a}, {z}",
                "pmovmskb {mask:e}, {a}",
                a = out(xmm_reg) _,
                z = out(xmm_reg) _,
                mask = out(reg) mask,
                g = in(reg) g,
                options(nostack, preserves_flags)
            );
            g = g.add(16);
        }
        if mask != 0xffff {
            return false;
        }
        rem -= 16;
    }
    // SAFETY: `rem < 16` bytes remain readable at `g`.
    unsafe { is_zero_small(g, rem) }
}

/// Checks whether `len` bytes of guest memory at `at` are all zero using SIMD loads.
///
/// # Safety
/// `at` has `len` valid bytes of guest memory.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn is_zero_guest(at: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if len >= 8 {
        // SAFETY: `len >= 8`, so 8 bytes are readable at `at`.
        if unsafe { load_word(at) } != 0 {
            return false;
        }
        if len == 8 {
            return true;
        }
    }
    if len < 16 {
        // SAFETY: `len < 16` bytes are readable at `at`.
        return unsafe { is_zero_small(at, len) };
    }
    let head = (at as usize).wrapping_neg() & 15;
    if head != 0 {
        // SAFETY: `head < 16 <= len`.
        if !unsafe { is_zero_small(at, head) } {
            return false;
        }
    }
    // SAFETY: `head <= len`, and `g` is now 16-byte aligned.
    let mut g = unsafe { at.add(head) };
    let mut rem = len - head;
    if rem >= 128 && has_avx2() {
        // SAFETY: `g` is 16-byte aligned, `rem` bytes are valid, and AVX2 is supported.
        return unsafe { is_zero_aligned_avx2(g, rem) };
    }
    while rem >= 64 {
        let mask: u32;
        // SAFETY: `g` is 16-byte aligned and `rem >= 64`.
        unsafe {
            asm!(
                "pxor {z}, {z}",
                "movdqa {a}, [{g}]",
                "por {a}, [{g} + 16]",
                "movdqa {b}, [{g} + 32]",
                "por {b}, [{g} + 48]",
                "por {a}, {b}",
                "pcmpeqb {a}, {z}",
                "pmovmskb {mask:e}, {a}",
                a = out(xmm_reg) _,
                b = out(xmm_reg) _,
                z = out(xmm_reg) _,
                mask = out(reg) mask,
                g = in(reg) g,
                options(nostack, preserves_flags)
            );
            g = g.add(64);
        }
        if mask != 0xffff {
            return false;
        }
        rem -= 64;
    }
    while rem >= 16 {
        let mask: u32;
        // SAFETY: `g` is 16-byte aligned and `rem >= 16`.
        unsafe {
            asm!(
                "pxor {z}, {z}",
                "movdqa {a}, [{g}]",
                "pcmpeqb {a}, {z}",
                "pmovmskb {mask:e}, {a}",
                a = out(xmm_reg) _,
                z = out(xmm_reg) _,
                mask = out(reg) mask,
                g = in(reg) g,
                options(nostack, preserves_flags)
            );
            g = g.add(16);
        }
        if mask != 0xffff {
            return false;
        }
        rem -= 16;
    }
    // SAFETY: `rem < 16` bytes remain readable at `g`.
    unsafe { is_zero_small(g, rem) }
}

/// Compares `data` against guest memory at `at`, and writes `data` only if it differs.
/// Returns `true` if guest memory was modified, `false` if it already held `data`.
///
/// # Safety
/// `at` has as many bytes of guest memory as `data`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn copy_in_if_changed(at: *mut u8, data: &[u8]) -> bool {
    let len = data.len();
    let from = data.as_ptr();
    match len {
        0 => false,
        4 if (at as usize) & 3 == 0 => {
            // SAFETY: `at` is 4-byte aligned in guest memory and `from` has 4 bytes.
            unsafe {
                let h = from.cast::<u32>().read_unaligned();
                let g: u32;
                asm!(
                    "mov {g:e}, [{at}]",
                    g = out(reg) g,
                    at = in(reg) at,
                    options(nostack, preserves_flags)
                );
                if g == h {
                    return false;
                }
                asm!(
                    "mov [{at}], {h:e}",
                    at = in(reg) at,
                    h = in(reg) h,
                    options(nostack, preserves_flags)
                );
            }
            true
        }
        8 if (at as usize) & 7 == 0 => {
            // SAFETY: `at` is 8-byte aligned in guest memory and `from` has 8 bytes.
            unsafe {
                let h = from.cast::<u64>().read_unaligned();
                let g = load_word(at);
                if g == h {
                    return false;
                }
                store_word(at, h);
            }
            true
        }
        12 if (at as usize) & 3 == 0 => {
            // SAFETY: `at` is 4-byte aligned with 12 bytes in guest memory and `from` has 12 bytes.
            unsafe {
                let h0 = from.cast::<u32>().read_unaligned();
                let h1 = from.add(4).cast::<u32>().read_unaligned();
                let h2 = from.add(8).cast::<u32>().read_unaligned();
                let (g0, g1, g2): (u32, u32, u32);
                asm!(
                    "mov {g0:e}, [{at}]",
                    "mov {g1:e}, [{at} + 4]",
                    "mov {g2:e}, [{at} + 8]",
                    g0 = out(reg) g0,
                    g1 = out(reg) g1,
                    g2 = out(reg) g2,
                    at = in(reg) at,
                    options(nostack, preserves_flags)
                );
                if g0 == h0 && g1 == h1 && g2 == h2 {
                    return false;
                }
                asm!(
                    "mov [{at}], {h0:e}",
                    "mov [{at} + 4], {h1:e}",
                    "mov [{at} + 8], {h2:e}",
                    at = in(reg) at,
                    h0 = in(reg) h0,
                    h1 = in(reg) h1,
                    h2 = in(reg) h2,
                    options(nostack, preserves_flags)
                );
            }
            true
        }
        16 if (at as usize) & 15 == 0 => {
            // SAFETY: `at` is 16-byte aligned in guest memory and `from` has 16 bytes.
            // Aligned 16-byte SSE2 loads/stores preserve 8-byte atomicity on x86-64 WB memory.
            let mask: u32;
            unsafe {
                asm!(
                    "movdqa {g}, [{at}]",
                    "movdqu {h}, [{from}]",
                    "pcmpeqb {g}, {h}",
                    "pmovmskb {mask:e}, {g}",
                    "cmp {mask:e}, 0xffff",
                    "je 2f",
                    "movdqa [{at}], {h}",
                    "2:",
                    g = out(xmm_reg) _,
                    h = out(xmm_reg) _,
                    mask = out(reg) mask,
                    at = in(reg) at,
                    from = in(reg) from,
                    options(nostack)
                );
            }
            mask != 0xffff
        }
        _ => {
            // SAFETY: caller's guarantee.
            if unsafe { matches_guest(at, data) } {
                false
            } else {
                // SAFETY: caller's guarantee.
                unsafe { copy_in(at, data) };
                true
            }
        }
    }
}

/// Compares `data` against guest memory at `at` using SIMD loads from guest memory.
///
/// # Safety
/// `at` has as many bytes of guest memory as `data`.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn matches_guest(at: *const u8, data: &[u8]) -> bool {
    let len = data.len();
    if len == 0 {
        return true;
    }
    let h_base = data.as_ptr();
    if len == 4 && (at as usize) & 3 == 0 {
        // SAFETY: `at` is 4-byte aligned in guest memory and `h_base` has 4 bytes.
        unsafe {
            let g: u32;
            asm!(
                "mov {g:e}, [{at}]",
                g = out(reg) g,
                at = in(reg) at,
                options(nostack, preserves_flags)
            );
            return g == h_base.cast::<u32>().read_unaligned();
        }
    }
    if len >= 8 {
        // Fast first-word reject before aligning for SIMD.
        // SAFETY: `len >= 8`, so 8 bytes are readable at `at`.
        let g0 = unsafe { load_word(at) };
        // SAFETY: `len >= 8`, so 8 bytes are readable at `h_base`.
        let h0 = unsafe { h_base.cast::<u64>().read_unaligned() };
        if g0 != h0 {
            return false;
        }
        if len == 8 {
            return true;
        }
    }
    if len < 16 {
        // SAFETY: `len < 16` bytes are readable at `at` and `h_base`.
        return unsafe { matches_small(at, h_base, len) };
    }
    let head = (at as usize).wrapping_neg() & 15;
    if head != 0 {
        // SAFETY: `head < 16 <= len`.
        if !unsafe { matches_small(at, h_base, head) } {
            return false;
        }
    }
    // SAFETY: `head <= len`, and `g` is now 16-byte aligned.
    let mut g = unsafe { at.add(head) };
    // SAFETY: `head <= len`, so `h` stays within `data`.
    let mut h = unsafe { h_base.add(head) };
    let mut rem = len - head;
    if rem >= 128 && has_avx2() {
        // SAFETY: `g` is 16-byte aligned, `rem` bytes are valid, and AVX2 is supported.
        return unsafe { matches_aligned_avx2(g, h, rem) };
    }
    while rem >= 64 {
        let mask: u32;
        // SAFETY: `g` is 16-byte aligned in guest memory and `rem >= 64`. Aligned 16-byte SSE2
        // loads preserve 8-byte atomicity on every aligned 64-bit word on x86-64 WB memory.
        unsafe {
            asm!(
                "movdqa {a}, [{g}]",
                "movdqu {e}, [{h}]",
                "pcmpeqb {a}, {e}",
                "movdqa {b}, [{g} + 16]",
                "movdqu {f}, [{h} + 16]",
                "pcmpeqb {b}, {f}",
                "pand {a}, {b}",
                "movdqa {c}, [{g} + 32]",
                "movdqu {k}, [{h} + 32]",
                "pcmpeqb {c}, {k}",
                "pand {a}, {c}",
                "movdqa {d}, [{g} + 48]",
                "movdqu {m}, [{h} + 48]",
                "pcmpeqb {d}, {m}",
                "pand {a}, {d}",
                "pmovmskb {mask:e}, {a}",
                a = out(xmm_reg) _,
                b = out(xmm_reg) _,
                c = out(xmm_reg) _,
                d = out(xmm_reg) _,
                e = out(xmm_reg) _,
                f = out(xmm_reg) _,
                k = out(xmm_reg) _,
                m = out(xmm_reg) _,
                mask = out(reg) mask,
                g = in(reg) g,
                h = in(reg) h,
                options(nostack, preserves_flags)
            );
            g = g.add(64);
            h = h.add(64);
        }
        if mask != 0xffff {
            return false;
        }
        rem -= 64;
    }
    while rem >= 16 {
        let mask: u32;
        // SAFETY: `g` is 16-byte aligned and `rem >= 16`.
        unsafe {
            asm!(
                "movdqa {a}, [{g}]",
                "movdqu {b}, [{h}]",
                "pcmpeqb {a}, {b}",
                "pmovmskb {mask:e}, {a}",
                a = out(xmm_reg) _,
                b = out(xmm_reg) _,
                mask = out(reg) mask,
                g = in(reg) g,
                h = in(reg) h,
                options(nostack, preserves_flags)
            );
            g = g.add(16);
            h = h.add(16);
        }
        if mask != 0xffff {
            return false;
        }
        rem -= 16;
    }
    // SAFETY: `rem < 16` bytes remain readable at `g` and `h`.
    unsafe { matches_small(g, h, rem) }
}

/// # Safety
/// `from` is 8-byte aligned in guest memory, `count` 8-byte words can be read at `from` and
/// written at `to`, and the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_words_from_guest_avx2(mut from: *const u8, mut to: *mut u8, mut count: usize) {
    while ((from as usize) & 31) != 0 && count > 0 {
        // SAFETY: `count > 0`, so at least 1 word is valid.
        unsafe {
            asm!(
                "mov {v}, [{from}]",
                "mov [{to}], {v}",
                v = out(reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(8);
            to = to.add(8);
        }
        count -= 1;
    }
    while count >= 16 {
        // SAFETY: `from` is 32-byte aligned in guest memory; aligned 32-byte AVX2 loads preserve
        // 8-byte atomicity on every aligned 64-bit word on x86-64 WB memory.
        unsafe {
            asm!(
                "vmovdqa {a}, [{from}]",
                "vmovdqa {b}, [{from} + 32]",
                "vmovdqa {c}, [{from} + 64]",
                "vmovdqa {d}, [{from} + 96]",
                "vmovdqu [{to}], {a}",
                "vmovdqu [{to} + 32], {b}",
                "vmovdqu [{to} + 64], {c}",
                "vmovdqu [{to} + 96], {d}",
                a = out(ymm_reg) _,
                b = out(ymm_reg) _,
                c = out(ymm_reg) _,
                d = out(ymm_reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(128);
            to = to.add(128);
        }
        count -= 16;
    }
    while count >= 4 {
        // SAFETY: `from` is 32-byte aligned and `count >= 4` (32 bytes).
        unsafe {
            asm!(
                "vmovdqa {a}, [{from}]",
                "vmovdqu [{to}], {a}",
                a = out(ymm_reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(32);
            to = to.add(32);
        }
        count -= 4;
    }
    for n in 0..count {
        // SAFETY: the caller's.
        unsafe {
            asm!("mov {v}, [{from}]", "mov [{to}], {v}", v = out(reg) _, from = in(reg) from.add(8 * n), to = in(reg) to.add(8 * n), options(nostack, preserves_flags));
        }
    }
    // SAFETY: clear upper YMM state before returning to legacy SSE callers.
    unsafe { asm!("vzeroupper", options(nostack, preserves_flags)) };
}

/// # Safety
/// `to` is 8-byte aligned in guest memory, `count` 8-byte words can be read at `from` and
/// written at `to`, and the CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_words_to_guest_avx2(mut from: *const u8, mut to: *mut u8, mut count: usize) {
    while ((to as usize) & 31) != 0 && count > 0 {
        // SAFETY: `count > 0`, so at least 1 word is valid.
        unsafe {
            asm!(
                "mov {v}, [{from}]",
                "mov [{to}], {v}",
                v = out(reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(8);
            to = to.add(8);
        }
        count -= 1;
    }
    while count >= 16 {
        // SAFETY: `to` is 32-byte aligned in guest memory; aligned 32-byte AVX2 stores preserve
        // 8-byte atomicity on every aligned 64-bit word on x86-64 WB memory.
        unsafe {
            asm!(
                "vmovdqu {a}, [{from}]",
                "vmovdqu {b}, [{from} + 32]",
                "vmovdqu {c}, [{from} + 64]",
                "vmovdqu {d}, [{from} + 96]",
                "vmovdqa [{to}], {a}",
                "vmovdqa [{to} + 32], {b}",
                "vmovdqa [{to} + 64], {c}",
                "vmovdqa [{to} + 96], {d}",
                a = out(ymm_reg) _,
                b = out(ymm_reg) _,
                c = out(ymm_reg) _,
                d = out(ymm_reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(128);
            to = to.add(128);
        }
        count -= 16;
    }
    while count >= 4 {
        // SAFETY: `to` is 32-byte aligned and `count >= 4` (32 bytes).
        unsafe {
            asm!(
                "vmovdqu {a}, [{from}]",
                "vmovdqa [{to}], {a}",
                a = out(ymm_reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags)
            );
            from = from.add(32);
            to = to.add(32);
        }
        count -= 4;
    }
    for n in 0..count {
        // SAFETY: the caller's.
        unsafe {
            asm!("mov {v}, [{from}]", "mov [{to}], {v}", v = out(reg) _, from = in(reg) from.add(8 * n), to = in(reg) to.add(8 * n), options(nostack, preserves_flags));
        }
    }
    // SAFETY: clear upper YMM state before returning to legacy SSE callers.
    unsafe { asm!("vzeroupper", options(nostack, preserves_flags)) };
}

/// # Safety
/// `from` is 8-byte aligned in guest memory and `count` 8-byte words can be read at `from` and
/// written at `to`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_words_from_guest(mut from: *const u8, mut to: *mut u8, mut count: usize) {
    if count >= 16 && has_avx2() {
        // SAFETY: caller guarantees `from` is 8-byte aligned and `count` words are valid; AVX2 was
        // just detected.
        unsafe { copy_words_from_guest_avx2(from, to, count) };
        return;
    }
    if count >= 2 {
        if (from as usize) & 8 != 0 {
            // SAFETY: `count >= 2`, so at least 1 word is valid.
            unsafe {
                asm!(
                    "mov {v}, [{from}]",
                    "mov [{to}], {v}",
                    v = out(reg) _,
                    from = in(reg) from,
                    to = in(reg) to,
                    options(nostack, preserves_flags)
                );
                from = from.add(8);
                to = to.add(8);
            }
            count -= 1;
        }
        while count >= 8 {
            // SAFETY: `from` is 16-byte aligned in guest memory; aligned 16-byte SSE2 loads
            // preserve 8-byte atomicity on every aligned 64-bit word on x86-64 WB memory.
            unsafe {
                asm!(
                    "movdqa {a}, [{from}]",
                    "movdqa {b}, [{from} + 16]",
                    "movdqa {c}, [{from} + 32]",
                    "movdqa {d}, [{from} + 48]",
                    "movdqu [{to}], {a}",
                    "movdqu [{to} + 16], {b}",
                    "movdqu [{to} + 32], {c}",
                    "movdqu [{to} + 48], {d}",
                    a = out(xmm_reg) _,
                    b = out(xmm_reg) _,
                    c = out(xmm_reg) _,
                    d = out(xmm_reg) _,
                    from = in(reg) from,
                    to = in(reg) to,
                    options(nostack, preserves_flags)
                );
                from = from.add(64);
                to = to.add(64);
            }
            count -= 8;
        }
        while count >= 2 {
            // SAFETY: `from` is 16-byte aligned and `count >= 2` (16 bytes).
            unsafe {
                asm!(
                    "movdqa {a}, [{from}]",
                    "movdqu [{to}], {a}",
                    a = out(xmm_reg) _,
                    from = in(reg) from,
                    to = in(reg) to,
                    options(nostack, preserves_flags)
                );
                from = from.add(16);
                to = to.add(16);
            }
            count -= 2;
        }
    }
    for n in 0..count {
        // SAFETY: the caller's.
        unsafe {
            asm!("mov {v}, [{from}]", "mov [{to}], {v}", v = out(reg) _, from = in(reg) from.add(8 * n), to = in(reg) to.add(8 * n), options(nostack, preserves_flags));
        }
    }
}

/// # Safety
/// `to` is 8-byte aligned in guest memory and `count` 8-byte words can be read at `from` and
/// written at `to`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_words_to_guest(mut from: *const u8, mut to: *mut u8, mut count: usize) {
    if count >= 16 && has_avx2() {
        // SAFETY: caller guarantees `to` is 8-byte aligned and `count` words are valid; AVX2 was
        // just detected.
        unsafe { copy_words_to_guest_avx2(from, to, count) };
        return;
    }
    if count >= 2 {
        if (to as usize) & 8 != 0 {
            // SAFETY: `count >= 2`, so at least 1 word is valid.
            unsafe {
                asm!(
                    "mov {v}, [{from}]",
                    "mov [{to}], {v}",
                    v = out(reg) _,
                    from = in(reg) from,
                    to = in(reg) to,
                    options(nostack, preserves_flags)
                );
                from = from.add(8);
                to = to.add(8);
            }
            count -= 1;
        }
        while count >= 8 {
            // SAFETY: `to` is 16-byte aligned in guest memory; aligned 16-byte SSE2 stores
            // preserve 8-byte atomicity on every aligned 64-bit word on x86-64 WB memory.
            unsafe {
                asm!(
                    "movdqu {a}, [{from}]",
                    "movdqu {b}, [{from} + 16]",
                    "movdqu {c}, [{from} + 32]",
                    "movdqu {d}, [{from} + 48]",
                    "movdqa [{to}], {a}",
                    "movdqa [{to} + 16], {b}",
                    "movdqa [{to} + 32], {c}",
                    "movdqa [{to} + 48], {d}",
                    a = out(xmm_reg) _,
                    b = out(xmm_reg) _,
                    c = out(xmm_reg) _,
                    d = out(xmm_reg) _,
                    from = in(reg) from,
                    to = in(reg) to,
                    options(nostack, preserves_flags)
                );
                from = from.add(64);
                to = to.add(64);
            }
            count -= 8;
        }
        while count >= 2 {
            // SAFETY: `to` is 16-byte aligned and `count >= 2` (16 bytes).
            unsafe {
                asm!(
                    "movdqu {a}, [{from}]",
                    "movdqa [{to}], {a}",
                    a = out(xmm_reg) _,
                    from = in(reg) from,
                    to = in(reg) to,
                    options(nostack, preserves_flags)
                );
                from = from.add(16);
                to = to.add(16);
            }
            count -= 2;
        }
    }
    for n in 0..count {
        // SAFETY: the caller's.
        unsafe {
            asm!("mov {v}, [{from}]", "mov [{to}], {v}", v = out(reg) _, from = in(reg) from.add(8 * n), to = in(reg) to.add(8 * n), options(nostack, preserves_flags));
        }
    }
}

/// Types that are atomic, and valid when all their bytes are zero.
///
/// # Safety
/// Both have to be true.
pub unsafe trait Zero: Sync {}
// SAFETY: it is a number.
unsafe impl Zero for AtomicU8 {}
// SAFETY: it is a number.
unsafe impl Zero for AtomicU64 {}

/// A large table of zeros. The host only gives memory to the parts that are written.
pub struct Table<T: Zero> {
    base: *mut u8,
    count: usize,
    of: PhantomData<T>,
}
// SAFETY: it is memory that this table owns, with values that every thread may use.
unsafe impl<T: Zero> Send for Table<T> {}
// SAFETY: as above.
unsafe impl<T: Zero> Sync for Table<T> {}

impl<T: Zero> Table<T> {
    pub fn new(count: usize) -> Self {
        #[cfg(not(target_os = "macos"))]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        #[cfg(target_os = "macos")]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON;
        let size = (count * size_of::<T>()).max(1) as u64;
        let protection = libc::PROT_READ | libc::PROT_WRITE;
        let base = mmap(std::ptr::null_mut(), size, protection, flags, -1, 0);
        Self { base, count, of: PhantomData }
    }
}

impl<T: Zero> Deref for Table<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: the mapping has room for `count` of them, page-aligned and zero at first, which is a valid value.
        // Only shared references are ever made.
        unsafe { std::slice::from_raw_parts(self.base.cast(), self.count) }
    }
}

impl<T: Zero> Drop for Table<T> {
    fn drop(&mut self) {
        // SAFETY: references to the inside cannot live longer than `self`.
        unsafe { libc::munmap(self.base.cast(), (self.count * size_of::<T>()).max(1)) };
    }
}

/// What the host allows in a part of a view.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    None,
    Read,
    ReadWrite,
}

impl Access {
    /// That of it which `permission` allows as well.
    pub fn within(self, permission: Permission) -> Self {
        match self {
            _ if !permission.read => Self::None,
            Self::ReadWrite if !permission.write => Self::Read,
            _ => self,
        }
    }

    /// The most permissive access allowed by both `self` and `other`.
    #[cfg(target_os = "macos")]
    pub fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, _) | (_, Self::None) => Self::None,
            (Self::Read, _) | (_, Self::Read) => Self::Read,
            (Self::ReadWrite, Self::ReadWrite) => Self::ReadWrite,
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn protection(self) -> i32 {
        match self {
            Self::None => libc::PROT_NONE,
            Self::Read => libc::PROT_READ,
            Self::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
        }
    }

    #[cfg(target_os = "macos")]
    fn vm_prot(self) -> macos::VmProt {
        match self {
            Self::None => macos::VM_PROT_NONE,
            Self::Read => macos::VM_PROT_READ,
            Self::ReadWrite => macos::VM_PROT_READ | macos::VM_PROT_WRITE,
        }
    }
}

/// Reserved on both sides of a view, where every access faults: generated code checks an address before it adds small
/// offsets to it.
const AROUND: u64 = 0x2_0000;

/// A process's whole address space, reserved in the host's.
pub struct View {
    base: *mut u8,
    size: u64,
    #[cfg(target_os = "macos")]
    alloc_size: u64,
}
// SAFETY: the mapping belongs to no thread, and is only touched by generated code.
unsafe impl Send for View {}
// SAFETY: as above.
unsafe impl Sync for View {}

impl View {
    #[cfg(not(target_os = "macos"))]
    pub fn new(size: u64) -> Self {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        let all = mmap(std::ptr::null_mut(), size + 2 * AROUND, libc::PROT_NONE, flags, -1, 0);
        // SAFETY: it is inside of the new mapping.
        Self { base: unsafe { all.add(AROUND as usize) }, size }
    }

    #[cfg(target_os = "macos")]
    pub fn new(size: u64) -> Self {
        let alloc_size = size.next_multiple_of(macos::HOST_PAGE_SIZE) + 2 * AROUND;
        let mut all: u64 = 0;
        // SAFETY: reserves a fresh `VM_PROT_NONE` virtual address window for the guest view and
        // its 128 KiB guards on both sides.
        let kr = unsafe {
            macos::mach_vm_map(
                macos::task_self(),
                &mut all,
                alloc_size,
                0,
                macos::VM_FLAGS_ANYWHERE,
                macos::MACH_PORT_NULL,
                0,
                0,
                macos::VM_PROT_NONE,
                macos::VM_PROT_READ | macos::VM_PROT_WRITE,
                macos::VM_INHERIT_NONE,
            )
        };
        assert_eq!(
            kr,
            macos::KERN_SUCCESS,
            "the host cannot reserve {alloc_size:#x} bytes for guest view: kern_return={kr}"
        );
        // SAFETY: `AROUND` is inside the newly reserved range.
        Self { base: unsafe { (all as *mut u8).add(AROUND as usize) }, size, alloc_size }
    }

    pub fn base(&self) -> *mut u8 {
        self.base
    }

    fn at(&self, offset: u64, size: u64) -> *mut u8 {
        assert!(offset.checked_add(size).is_some_and(|end| end <= self.size));
        // SAFETY: it was just checked that it is inside of the reserved range.
        unsafe { self.base.add(offset as usize) }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn map(&self, at: u64, size: u64, memory: &Shared, offset: u64, access: Access) {
        memory.at(offset, size as usize);
        let flags = libc::MAP_SHARED | libc::MAP_FIXED | libc::MAP_NORESERVE;
        let file = memory.file.as_raw_fd();
        mmap(self.at(at, size), size, access.protection(), flags, file, offset);
    }

    #[cfg(target_os = "macos")]
    pub fn map(&self, at: u64, size: u64, memory: &Shared, offset: u64, access: Access) {
        assert!(
            at.is_multiple_of(macos::HOST_PAGE_SIZE)
                && size.is_multiple_of(macos::HOST_PAGE_SIZE)
                && offset.is_multiple_of(macos::HOST_PAGE_SIZE),
            "macOS view mapping must be 16 KiB aligned"
        );
        memory.at(offset, size as usize);
        let mut dst = self.at(at, size) as u64;
        // SAFETY: `dst..dst + size` lies inside the reserved guest view, and `memory.entry`
        // backs guest main memory. `VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE` atomically replaces
        // the subrange without releasing the VA reservation.
        let kr = unsafe {
            macos::mach_vm_map(
                macos::task_self(),
                &mut dst,
                size,
                0,
                macos::VM_FLAGS_FIXED | macos::VM_FLAGS_OVERWRITE,
                memory.entry,
                offset,
                0,
                access.vm_prot(),
                macos::VM_PROT_READ | macos::VM_PROT_WRITE,
                macos::VM_INHERIT_NONE,
            )
        };
        assert_eq!(kr, macos::KERN_SUCCESS, "guest view mach_vm_map failed: kern_return={kr}");
    }

    #[cfg(not(target_os = "macos"))]
    pub fn protect(&self, at: u64, size: u64, access: Access) {
        // SAFETY: the range is inside of the reserved one, where Rust has no references.
        let error = unsafe {
            libc::mprotect(self.at(at, size).cast::<c_void>(), size as usize, access.protection())
        };
        assert_eq!(error, 0, "the guest's view: {}", std::io::Error::last_os_error());
    }

    #[cfg(target_os = "macos")]
    pub fn protect(&self, at: u64, size: u64, access: Access) {
        assert!(
            at.is_multiple_of(macos::HOST_PAGE_SIZE) && size.is_multiple_of(macos::HOST_PAGE_SIZE),
            "macOS view protect must be 16 KiB aligned"
        );
        let dst = self.at(at, size) as u64;
        // SAFETY: `dst..dst + size` lies inside the reserved guest view where Rust holds no references.
        let kr =
            unsafe { macos::mach_vm_protect(macos::task_self(), dst, size, 0, access.vm_prot()) };
        assert_eq!(kr, macos::KERN_SUCCESS, "guest view mach_vm_protect failed: kern_return={kr}");
    }

    #[cfg(not(target_os = "macos"))]
    pub fn unmap(&self, at: u64, size: u64) {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED;
        mmap(self.at(at, size), size, libc::PROT_NONE, flags, -1, 0);
    }

    #[cfg(target_os = "macos")]
    pub fn unmap(&self, at: u64, size: u64) {
        assert!(
            at.is_multiple_of(macos::HOST_PAGE_SIZE) && size.is_multiple_of(macos::HOST_PAGE_SIZE),
            "macOS view unmap must be 16 KiB aligned"
        );
        let mut dst = self.at(at, size) as u64;
        // SAFETY: `dst..dst + size` lies inside the reserved guest view. Atomically replaces the
        // range with an anonymous `VM_PROT_NONE` reservation so the window stays reserved.
        let kr = unsafe {
            macos::mach_vm_map(
                macos::task_self(),
                &mut dst,
                size,
                0,
                macos::VM_FLAGS_FIXED | macos::VM_FLAGS_OVERWRITE,
                macos::MACH_PORT_NULL,
                0,
                0,
                macos::VM_PROT_NONE,
                macos::VM_PROT_READ | macos::VM_PROT_WRITE,
                macos::VM_INHERIT_NONE,
            )
        };
        assert_eq!(kr, macos::KERN_SUCCESS, "guest view unmap failed: kern_return={kr}");
    }
}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: whoever has the address promised to keep the address space ([`super::AddressSpace::host_view`]).
        unsafe {
            let all = self.base.sub(AROUND as usize);
            #[cfg(not(target_os = "macos"))]
            libc::munmap(all.cast(), (self.size + 2 * AROUND) as usize);
            #[cfg(target_os = "macos")]
            {
                let _ = macos::mach_vm_deallocate(macos::task_self(), all as u64, self.alloc_size);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Shared;

    #[test]
    fn simd_copy_and_matches_agree_across_alignments_and_sizes() {
        let shared = Shared::new(0x10000);
        let sizes = [
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128,
            129, 192, 255, 256, 257, 513, 4096,
        ];
        for offset in 0u64..32 {
            for &size in &sizes {
                let mut src = vec![0u8; size];
                for (i, b) in src.iter_mut().enumerate() {
                    *b = ((i as u64).wrapping_mul(37).wrapping_add(offset).wrapping_add(1)) as u8;
                }
                shared.copy_in(offset, &src);
                assert!(shared.matches(offset, &src), "match failed off={offset} size={size}");
                assert!(
                    !shared.copy_in_if_changed(offset, &src),
                    "copy_in_if_changed reported change on identical data off={offset} size={size}"
                );
                let mut dst = vec![0xA5u8; size];
                shared.copy_out(offset, &mut dst);
                assert_eq!(dst, src, "copy_out mismatch off={offset} size={size}");
                if size > 0 {
                    for flip in [0, size / 2, size - 1] {
                        src[flip] ^= 0xFF;
                        assert!(
                            !shared.matches(offset, &src),
                            "mismatch missed off={offset} size={size} flip={flip}"
                        );
                        assert!(
                            shared.copy_in_if_changed(offset, &src),
                            "copy_in_if_changed missed change off={offset} size={size} flip={flip}"
                        );
                        assert!(
                            !shared.copy_in_if_changed(offset, &src),
                            "copy_in_if_changed repeat change off={offset} size={size} flip={flip}"
                        );
                        shared.copy_out(offset, &mut dst);
                        assert_eq!(
                            dst, src,
                            "copy_in_if_changed wrote wrong bytes off={offset} size={size} flip={flip}"
                        );
                        src[flip] ^= 0xFF;
                        assert!(shared.copy_in_if_changed(offset, &src));
                    }
                }
                shared.fill(offset, size as u64, 0);
                assert!(
                    shared.is_zero(offset, size),
                    "is_zero false on zeroed off={offset} size={size}"
                );
                if size > 0 {
                    for pos in [0, size / 2, size - 1] {
                        shared.store::<u8>(offset + pos as u64, 1);
                        assert!(
                            !shared.is_zero(offset, size),
                            "is_zero missed non-zero byte off={offset} size={size} pos={pos}"
                        );
                        shared.store::<u8>(offset + pos as u64, 0);
                    }
                    assert!(shared.is_zero(offset, size));
                }
            }
        }
    }
}
