//! The host's mappings, and the instructions that access guest memory.
//!
//! Guest memory is only touched by the assembly here, by generated code and by the graphics card. Rust never has a
//! reference to it, and so its rules for data races and for atomics of different sizes do not apply. On x86-64 each load
//! is an acquire and each store a release, and one of up to eight bytes that is aligned is never torn.

use std::arch::asm;
use std::ffi::c_void;
use std::fs::File;
use std::marker::PhantomData;
use std::ops::Deref;
use std::os::fd::{AsRawFd, FromRawFd};
use std::sync::atomic::{AtomicU8, AtomicU64};

use bytemuck::{Pod, bytes_of, cast};

use crate::types::{Atomic, Permission};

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
    base.cast()
}

/// Main memory: a file without a name, mapped once and as a whole.
pub struct Shared {
    base: *mut u8,
    size: u64,
    file: File,
}
// SAFETY: the mapping belongs to no thread, and all accesses are by instructions that may race.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

impl Shared {
    pub fn new(size: u64) -> Self {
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
        Self { base, size, file }
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    #[inline(always)]
    fn at(&self, offset: u64, size: usize) -> *mut u8 {
        let inside = offset.checked_add(size as u64).is_some_and(|end| end <= self.size);
        assert!(inside, "{offset:#x} is outside of memory");
        // SAFETY: it was just checked that it is inside of the mapping.
        unsafe { self.base.add(offset as usize) }
    }

    #[inline(always)]
    pub fn load<T: Pod>(&self, offset: u64) -> T {
        let at = self.at(offset, size_of::<T>());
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

    #[inline(always)]
    pub fn store<T: Pod>(&self, offset: u64, value: T) {
        let at = self.at(offset, size_of::<T>());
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

    pub fn copy_out(&self, offset: u64, out: &mut [u8]) {
        let at = self.at(offset, out.len());
        // SAFETY: `at` has as many bytes as `out`.
        unsafe { copy_out(at, out) }
    }

    pub fn copy_in(&self, offset: u64, data: &[u8]) {
        let at = self.at(offset, data.len());
        // SAFETY: `at` has as many bytes as `data`.
        unsafe { copy_in(at, data) }
    }

    /// Whether these bytes are there.
    pub fn matches(&self, offset: u64, data: &[u8]) -> bool {
        let at = self.at(offset, data.len());
        let (words, rest) = data.as_chunks::<8>();
        let mut done = 0;
        for word in words {
            // SAFETY: `at` has as many bytes as `data`.
            if unsafe { load_word(at.add(done)) } != u64::from_ne_bytes(*word) {
                return false;
            }
            done += 8;
        }
        let mut last = [0; 8];
        // SAFETY: as above, and `last` has room for the less than eight bytes that are left.
        unsafe { copy_part(at.add(done), last.as_mut_ptr(), rest.len()) };
        last[..rest.len()] == *rest
    }

    pub fn fill(&self, offset: u64, size: u64, byte: u8) {
        let at = self.at(offset, usize::try_from(size).expect("a size of the host"));
        // SAFETY: there are `size` bytes at `at`, and the direction flag is clear, as it always is between functions.
        unsafe {
            asm!("rep stosb", inout("rcx") size => _, inout("rdi") at => _, in("al") byte, options(nostack, preserves_flags));
        }
    }

    /// Gives whole pages back to the host. They read as zero.
    pub fn discard(&self, offset: u64, size: u64) {
        self.at(offset, usize::try_from(size).expect("a size of the host"));
        let mode = libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE;
        let (offset, size) = (offset.cast_signed(), size.cast_signed());
        // SAFETY: it only changes what is in the file, which is guest memory.
        let error = unsafe { libc::fallocate(self.file.as_raw_fd(), mode, offset, size) };
        assert_eq!(error, 0, "guest memory: {}", std::io::Error::last_os_error());
    }

    /// Writes `new` if there is `expected`, as one operation against every other access, and returns what was there.
    #[inline(always)]
    pub fn compare_exchange<T: Atomic>(&self, offset: u64, expected: T, new: T) -> T {
        let at = self.at(offset, size_of::<T>());
        assert!(size_of::<T>() <= 8 || offset.is_multiple_of(16), "a 16-byte aligned address");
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
        // SAFETY: nobody else has the address: views map the file on their own.
        unsafe { libc::munmap(self.base.cast(), self.size.max(1) as usize) };
    }
}

/// # Safety
/// `at` has eight bytes of guest memory.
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
#[inline(always)]
unsafe fn store_word(at: *mut u8, value: u64) {
    // SAFETY: the caller's.
    unsafe {
        asm!("mov [{at}], {v}", v = in(reg) value, at = in(reg) at, options(nostack, preserves_flags));
    }
}

/// How many bytes come before `at` is a multiple of eight, and how many whole words follow.
fn parts(at: *const u8, size: usize) -> (usize, usize) {
    let head = ((at as usize).wrapping_neg() % 8).min(size);
    (head, (size - head) / 8)
}

/// Copies less than eight bytes. The half word that is aligned when they start or end at a whole word is not torn.
///
/// # Safety
/// `count` bytes can be read at `from` and written at `to`.
#[inline(always)]
unsafe fn copy_part(from: *const u8, to: *mut u8, count: usize) {
    if count == 4 {
        // SAFETY: the caller's.
        unsafe {
            asm!("mov {v:e}, [{from}]", "mov [{to}], {v:e}", v = out(reg) _, from = in(reg) from, to = in(reg) to, options(nostack, preserves_flags));
        }
        return;
    }
    // SAFETY: the caller's.
    unsafe { copy_bytes(from, to, count) }
}

/// Copies words that are aligned in guest memory, so that none of them is torn, and what is around them.
///
/// # Safety
/// `at` has as many bytes of guest memory as `out`.
unsafe fn copy_out(at: *const u8, out: &mut [u8]) {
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
unsafe fn copy_in(at: *mut u8, data: &[u8]) {
    let (head, words) = parts(at, data.len());
    let from = data.as_ptr();
    // SAFETY: the three parts are inside of both, one after another. The direction flag is clear.
    unsafe {
        copy_part(from, at, head);
        copy_words_to_guest(from.add(head), at.add(head), words);
        let done = head + 8 * words;
        copy_part(from.add(done), at.add(done), data.len() - done);
    }
}

/// # Safety
/// `count` bytes can be read at `from` and written at `to`.
#[inline(always)]
unsafe fn copy_bytes(from: *const u8, to: *mut u8, count: usize) {
    for n in 0..count {
        // SAFETY: the caller's.
        unsafe {
            asm!("mov {v}, [{from}]", "mov [{to}], {v}", v = out(reg_byte) _, from = in(reg) from.add(n), to = in(reg) to.add(n), options(nostack, preserves_flags));
        }
    }
}

/// # Safety
/// `from` is 8-byte aligned in guest memory and `count` 8-byte words can be read at `from` and
/// written at `to`.
#[inline(always)]
unsafe fn copy_words_from_guest(mut from: *const u8, mut to: *mut u8, mut count: usize) {
    if count >= 8 {
        if (from as usize) & 8 != 0 {
            // SAFETY: `count >= 8`, so at least 1 word is valid.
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
    }
    while count >= 4 {
        // SAFETY: the caller's.
        unsafe {
            asm!(
                "mov {a}, [{from}]",
                "mov {b}, [{from} + 8]",
                "mov {c}, [{from} + 16]",
                "mov {d}, [{from} + 24]",
                "mov [{to}], {a}",
                "mov [{to} + 8], {b}",
                "mov [{to} + 16], {c}",
                "mov [{to} + 24], {d}",
                a = out(reg) _,
                b = out(reg) _,
                c = out(reg) _,
                d = out(reg) _,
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
}

/// # Safety
/// `to` is 8-byte aligned in guest memory and `count` 8-byte words can be read at `from` and
/// written at `to`.
#[inline(always)]
unsafe fn copy_words_to_guest(mut from: *const u8, mut to: *mut u8, mut count: usize) {
    if count >= 8 {
        if (to as usize) & 8 != 0 {
            // SAFETY: `count >= 8`, so at least 1 word is valid.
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
    }
    while count >= 4 {
        // SAFETY: the caller's.
        unsafe {
            asm!(
                "mov {a}, [{from}]",
                "mov {b}, [{from} + 8]",
                "mov {c}, [{from} + 16]",
                "mov {d}, [{from} + 24]",
                "mov [{to}], {a}",
                "mov [{to} + 8], {b}",
                "mov [{to} + 16], {c}",
                "mov [{to} + 24], {d}",
                a = out(reg) _,
                b = out(reg) _,
                c = out(reg) _,
                d = out(reg) _,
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
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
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

    fn protection(self) -> i32 {
        match self {
            Self::None => libc::PROT_NONE,
            Self::Read => libc::PROT_READ,
            Self::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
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
}
// SAFETY: the mapping belongs to no thread, and is only touched by generated code.
unsafe impl Send for View {}
// SAFETY: as above.
unsafe impl Sync for View {}

impl View {
    pub fn new(size: u64) -> Self {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        let all = mmap(std::ptr::null_mut(), size + 2 * AROUND, libc::PROT_NONE, flags, -1, 0);
        // SAFETY: it is inside of the new mapping.
        Self { base: unsafe { all.add(AROUND as usize) }, size }
    }

    pub fn base(&self) -> *mut u8 {
        self.base
    }

    fn at(&self, offset: u64, size: u64) -> *mut u8 {
        assert!(offset.checked_add(size).is_some_and(|end| end <= self.size));
        // SAFETY: it was just checked that it is inside of the reserved range.
        unsafe { self.base.add(offset as usize) }
    }

    pub fn map(&self, at: u64, size: u64, memory: &Shared, offset: u64, access: Access) {
        memory.at(offset, size as usize);
        let flags = libc::MAP_SHARED | libc::MAP_FIXED | libc::MAP_NORESERVE;
        let file = memory.file.as_raw_fd();
        mmap(self.at(at, size), size, access.protection(), flags, file, offset);
    }

    pub fn protect(&self, at: u64, size: u64, access: Access) {
        // SAFETY: the range is inside of the reserved one, where Rust has no references.
        let error = unsafe {
            libc::mprotect(self.at(at, size).cast::<c_void>(), size as usize, access.protection())
        };
        assert_eq!(error, 0, "the guest's view: {}", std::io::Error::last_os_error());
    }

    pub fn unmap(&self, at: u64, size: u64) {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED;
        mmap(self.at(at, size), size, libc::PROT_NONE, flags, -1, 0);
    }
}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: whoever has the address promised to keep the address space ([`super::AddressSpace::host_view`]).
        unsafe {
            let all = self.base.sub(AROUND as usize);
            libc::munmap(all.cast(), (self.size + 2 * AROUND) as usize);
        }
    }
}
