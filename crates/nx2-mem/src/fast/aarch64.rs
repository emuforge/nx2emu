//! AArch64 guest memory access primitives (loads, stores, atomics, bulk copies, and comparisons).
//!
//! Guest memory is only touched by the assembly here, by generated code, and by the graphics card.
//! Rust never holds a reference to guest memory. Aligned 1/2/4/8-byte loads and stores use
//! `ldar`/`stlr` (single-copy atomic with Acquire/Release ordering); unaligned accesses use plain
//! loads/stores paired with `dmb ishld` / `dmb ish`. Compare-exchange uses LSE (`casal`/`caspal`)
//! when available (always on Apple Silicon) with an ARMv8.0 LL/SC (`ldaxr`/`stlxr`, `ldaxp`/`stlxp`)
//! fallback, and handles unaligned 2/4/8-byte exchanges without triggering AArch64 alignment faults.

use std::arch::asm;
use std::sync::Mutex;

use bytemuck::{Pod, bytes_of, cast};

use crate::types::Atomic;

#[cfg(not(target_os = "macos"))]
use std::sync::atomic::{AtomicU8, Ordering};

/// Cached runtime check for ARMv8.1 `FEAT_LSE` support on Linux/Android (0 = unknown, 1 = no, 2 = yes).
#[cfg(not(target_os = "macos"))]
static LSE_STATE: AtomicU8 = AtomicU8::new(0);

#[cfg(not(target_os = "macos"))]
#[cold]
#[inline(never)]
fn detect_lse() -> bool {
    let supported = std::arch::is_aarch64_feature_detected!("lse");
    LSE_STATE.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
    supported
}

#[inline(always)]
fn has_lse() -> bool {
    #[cfg(target_os = "macos")]
    {
        // Apple Silicon (M1+) always implements ARMv8.4-A including FEAT_LSE and FEAT_LSE2.
        true
    }
    #[cfg(not(target_os = "macos"))]
    {
        match LSE_STATE.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => detect_lse(),
        }
    }
}

/// Loads one `Pod` value from guest memory at `at` with Acquire semantics.
///
/// # Safety
/// `size_of::<T>()` bytes must be valid for reading at `at` in guest main memory.
#[inline(always)]
pub(super) unsafe fn load<T: Pod>(at: *const u8) -> T {
    let mut value = T::zeroed();
    let out = bytemuck::bytes_of_mut(&mut value);
    // SAFETY: caller guarantees `at` has `size_of::<T>()` valid bytes of guest memory.
    unsafe {
        match out.len() {
            1 => {
                let v: u32;
                asm!(
                    "ldarb {v:w}, [{at}]",
                    v = out(reg) v,
                    at = in(reg) at,
                    options(nostack, preserves_flags),
                );
                out[0] = v as u8;
            }
            2 => {
                let v: u32;
                if (at as usize) & 1 == 0 {
                    asm!(
                        "ldarh {v:w}, [{at}]",
                        v = out(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                } else {
                    asm!(
                        "ldrh {v:w}, [{at}]",
                        "dmb ishld",
                        v = out(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                }
                out.copy_from_slice(&(v as u16).to_le_bytes());
            }
            4 => {
                let v: u32;
                if (at as usize) & 3 == 0 {
                    asm!(
                        "ldar {v:w}, [{at}]",
                        v = out(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                } else {
                    asm!(
                        "ldr {v:w}, [{at}]",
                        "dmb ishld",
                        v = out(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                }
                out.copy_from_slice(&v.to_le_bytes());
            }
            8 => {
                let v: u64;
                if (at as usize) & 7 == 0 {
                    asm!(
                        "ldar {v}, [{at}]",
                        v = out(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                } else {
                    asm!(
                        "ldr {v}, [{at}]",
                        "dmb ishld",
                        v = out(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                }
                out.copy_from_slice(&v.to_le_bytes());
            }
            _ => copy_out(at, out),
        }
    }
    value
}

/// Stores one `Pod` value to guest memory at `at` with Release semantics.
///
/// # Safety
/// `size_of::<T>()` bytes must be valid for writing at `at` in guest main memory.
#[inline(always)]
pub(super) unsafe fn store<T: Pod>(at: *mut u8, value: T) {
    // SAFETY: caller guarantees `at` has `size_of::<T>()` valid bytes of guest memory.
    unsafe {
        match size_of::<T>() {
            1 => {
                let v = u32::from(cast::<T, u8>(value));
                asm!(
                    "stlrb {v:w}, [{at}]",
                    v = in(reg) v,
                    at = in(reg) at,
                    options(nostack, preserves_flags),
                );
            }
            2 => {
                let v = u32::from(cast::<T, u16>(value));
                if (at as usize) & 1 == 0 {
                    asm!(
                        "stlrh {v:w}, [{at}]",
                        v = in(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                } else {
                    asm!(
                        "dmb ish",
                        "strh {v:w}, [{at}]",
                        v = in(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                }
            }
            4 => {
                let v: u32 = cast(value);
                if (at as usize) & 3 == 0 {
                    asm!(
                        "stlr {v:w}, [{at}]",
                        v = in(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                } else {
                    asm!(
                        "dmb ish",
                        "str {v:w}, [{at}]",
                        v = in(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                }
            }
            8 => {
                let v: u64 = cast(value);
                if (at as usize) & 7 == 0 {
                    asm!(
                        "stlr {v}, [{at}]",
                        v = in(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                } else {
                    asm!(
                        "dmb ish",
                        "str {v}, [{at}]",
                        v = in(reg) v,
                        at = in(reg) at,
                        options(nostack, preserves_flags),
                    );
                }
            }
            _ => copy_in(at, bytes_of(&value)),
        }
    }
}

/// Performs an atomic compare-exchange in guest memory at `base + offset`.
///
/// Supports naturally aligned 1/2/4/8/16-byte exchanges directly in hardware, unaligned 2/4/8-byte
/// exchanges inside an 8-byte word or 16-byte granule via lock-free aligned CAS loops, and rare
/// 16-byte-granule-straddling exchanges serialized by `cross_granule`.
///
/// # Safety
/// `base` must point to at least `mem_size` bytes of live guest main memory, and
/// `offset + size_of::<T>() <= mem_size`.
#[inline(always)]
pub(super) unsafe fn compare_exchange<T: Atomic>(
    base: *mut u8,
    mem_size: u64,
    offset: u64,
    expected: T,
    new: T,
    cross_granule: &Mutex<()>,
) -> T {
    let size = size_of::<T>();
    assert!(size <= 8 || offset.is_multiple_of(16), "a 16-byte aligned address");
    // SAFETY: caller guarantees `offset + size <= mem_size`.
    let at = unsafe { base.add(offset as usize) };
    // Fast path: naturally aligned 1/2/4/8/16-byte exchanges.
    if (at as usize) & (size - 1) == 0 {
        // SAFETY: `at` is aligned to `size` and has `size` valid bytes of guest memory.
        return unsafe {
            match size {
                1 => cast(cas1(at, cast(expected), cast(new))),
                2 => cast(cas2(at, cast(expected), cast(new))),
                4 => cast(cas4(at, cast(expected), cast(new))),
                8 => cast(cas8(at, cast(expected), cast(new))),
                _ => cast(cas16(at, cast(expected), cast(new))),
            }
        };
    }

    // Unaligned 2/4/8-byte exchange fitting inside a single 8-byte aligned word.
    let off8 = (offset & 7) as usize;
    let aligned8 = offset & !7;
    if off8 + size <= 8 && aligned8 + 8 <= mem_size {
        // SAFETY: `aligned8 + 8 <= mem_size` and `aligned8` is 8-byte aligned.
        let word_ptr = unsafe { base.add(aligned8 as usize) };
        let exp_bytes = bytes_of(&expected);
        let new_bytes = bytes_of(&new);
        // SAFETY: `word_ptr` is 8-byte aligned with 8 valid bytes of guest memory.
        let mut cur = unsafe { load_u64_aligned(word_ptr) };
        loop {
            let mut bytes = cur.to_le_bytes();
            if &bytes[off8..off8 + size] != exp_bytes {
                let mut found = T::zeroed();
                bytemuck::bytes_of_mut(&mut found).copy_from_slice(&bytes[off8..off8 + size]);
                return found;
            }
            bytes[off8..off8 + size].copy_from_slice(new_bytes);
            let next = u64::from_le_bytes(bytes);
            // SAFETY: `word_ptr` is 8-byte aligned with 8 valid bytes of guest memory.
            let actual = unsafe { cas8(word_ptr, cur, next) };
            if actual == cur {
                return expected;
            }
            cur = actual;
        }
    }

    // Unaligned 2/4/8-byte exchange crossing an 8-byte boundary within a 16-byte aligned granule.
    let off16 = (offset & 15) as usize;
    let aligned16 = offset & !15;
    if off16 + size <= 16 && aligned16 + 16 <= mem_size {
        // SAFETY: `aligned16 + 16 <= mem_size` and `aligned16` is 16-byte aligned.
        let ptr16 = unsafe { base.add(aligned16 as usize) };
        let exp_bytes = bytes_of(&expected);
        let new_bytes = bytes_of(&new);
        // SAFETY: `ptr16` is 16-byte aligned with 16 valid bytes of guest memory.
        let mut cur = unsafe { [load_u64_aligned(ptr16), load_u64_aligned(ptr16.add(8))] };
        let mut verified = false;
        loop {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&cur[0].to_le_bytes());
            bytes[8..].copy_from_slice(&cur[1].to_le_bytes());
            if &bytes[off16..off16 + size] != exp_bytes {
                if verified {
                    let mut found = T::zeroed();
                    bytemuck::bytes_of_mut(&mut found).copy_from_slice(&bytes[off16..off16 + size]);
                    return found;
                }
                // Confirm an untorn 16-byte snapshot before reporting mismatch.
                // SAFETY: `ptr16` is 16-byte aligned with 16 valid bytes of guest memory.
                let actual = unsafe { cas16(ptr16, cur, cur) };
                if actual == cur {
                    let mut found = T::zeroed();
                    bytemuck::bytes_of_mut(&mut found).copy_from_slice(&bytes[off16..off16 + size]);
                    return found;
                }
                cur = actual;
                verified = true;
                continue;
            }
            bytes[off16..off16 + size].copy_from_slice(new_bytes);
            let next = [
                u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")),
                u64::from_le_bytes(bytes[8..].try_into().expect("8 bytes")),
            ];
            // SAFETY: `ptr16` is 16-byte aligned with 16 valid bytes of guest memory.
            let actual = unsafe { cas16(ptr16, cur, next) };
            if actual == cur {
                return expected;
            }
            cur = actual;
            verified = true;
        }
    }

    // Rare unaligned 2/4/8-byte exchange crossing a 16-byte granule boundary within one page.
    let _guard = cross_granule.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut found = T::zeroed();
    // SAFETY: `at` has `size` valid bytes of guest memory.
    unsafe { copy_out(at, bytemuck::bytes_of_mut(&mut found)) };
    if found == expected {
        // SAFETY: `at` has `size` valid bytes of guest memory.
        unsafe { copy_in(at, bytes_of(&new)) };
    }
    found
}

/// # Safety
/// `at` is 8-byte aligned and has 8 valid bytes of guest memory.
#[inline(always)]
unsafe fn load_u64_aligned(at: *const u8) -> u64 {
    let v: u64;
    // SAFETY: caller guarantees 8-byte alignment and validity.
    unsafe {
        asm!(
            "ldar {v}, [{at}]",
            v = out(reg) v,
            at = in(reg) at,
            options(nostack, preserves_flags),
        );
    }
    v
}

/// # Safety
/// `at` has 8 valid bytes of guest memory (may be unaligned).
#[inline(always)]
unsafe fn load_word_unaligned(at: *const u8) -> u64 {
    let v: u64;
    // SAFETY: caller guarantees 8 valid bytes at `at`.
    unsafe {
        asm!(
            "ldr {v}, [{at}]",
            v = out(reg) v,
            at = in(reg) at,
            options(nostack, preserves_flags),
        );
    }
    v
}

#[target_feature(enable = "lse")]
unsafe fn cas1_lse(at: *mut u8, expected: u8, new: u8) -> u8 {
    let mut found = u32::from(expected);
    let new = u32::from(new);
    // SAFETY: caller guarantees `at` has 1 valid byte of guest memory and LSE is supported.
    unsafe {
        asm!(
            "casalb {found:w}, {new:w}, [{at}]",
            found = inout(reg) found,
            new = in(reg) new,
            at = in(reg) at,
            options(nostack, preserves_flags),
        );
    }
    found as u8
}

#[target_feature(enable = "lse")]
unsafe fn cas2_lse(at: *mut u8, expected: u16, new: u16) -> u16 {
    let mut found = u32::from(expected);
    let new = u32::from(new);
    // SAFETY: caller guarantees `at` is 2-byte aligned with 2 valid bytes and LSE is supported.
    unsafe {
        asm!(
            "casalh {found:w}, {new:w}, [{at}]",
            found = inout(reg) found,
            new = in(reg) new,
            at = in(reg) at,
            options(nostack, preserves_flags),
        );
    }
    found as u16
}

#[target_feature(enable = "lse")]
unsafe fn cas4_lse(at: *mut u8, expected: u32, new: u32) -> u32 {
    let mut found = expected;
    // SAFETY: caller guarantees `at` is 4-byte aligned with 4 valid bytes and LSE is supported.
    unsafe {
        asm!(
            "casal {found:w}, {new:w}, [{at}]",
            found = inout(reg) found,
            new = in(reg) new,
            at = in(reg) at,
            options(nostack, preserves_flags),
        );
    }
    found
}

#[target_feature(enable = "lse")]
unsafe fn cas8_lse(at: *mut u8, expected: u64, new: u64) -> u64 {
    let mut found = expected;
    // SAFETY: caller guarantees `at` is 8-byte aligned with 8 valid bytes and LSE is supported.
    unsafe {
        asm!(
            "casal {found}, {new}, [{at}]",
            found = inout(reg) found,
            new = in(reg) new,
            at = in(reg) at,
            options(nostack, preserves_flags),
        );
    }
    found
}

#[target_feature(enable = "lse")]
unsafe fn cas16_lse(at: *mut u8, expected: [u64; 2], new: [u64; 2]) -> [u64; 2] {
    let [mut lo, mut hi] = expected;
    let [new_lo, new_hi] = new;
    // SAFETY: caller guarantees `at` is 16-byte aligned with 16 valid bytes and LSE is supported.
    // `caspal` requires consecutive even/odd register pairs: (x0, x1) and (x2, x3).
    unsafe {
        asm!(
            "caspal x0, x1, x2, x3, [{at}]",
            inout("x0") lo,
            inout("x1") hi,
            in("x2") new_lo,
            in("x3") new_hi,
            at = in(reg) at,
            options(nostack, preserves_flags),
        );
    }
    [lo, hi]
}

#[cfg(not(target_os = "macos"))]
unsafe fn cas1_llsc(at: *mut u8, expected: u8, new: u8) -> u8 {
    let exp = u32::from(expected);
    let new = u32::from(new);
    let found: u32;
    // SAFETY: caller guarantees `at` has 1 valid byte of guest memory.
    unsafe {
        asm!(
            "2:",
            "ldaxrb {found:w}, [{at}]",
            "cmp {found:w}, {exp:w}",
            "b.ne 3f",
            "stlxrb {st:w}, {new:w}, [{at}]",
            "cbnz {st:w}, 2b",
            "b 4f",
            "3:",
            "clrex",
            "4:",
            at = in(reg) at,
            exp = in(reg) exp,
            new = in(reg) new,
            found = out(reg) found,
            st = out(reg) _,
            options(nostack),
        );
    }
    found as u8
}

#[cfg(not(target_os = "macos"))]
unsafe fn cas2_llsc(at: *mut u8, expected: u16, new: u16) -> u16 {
    let exp = u32::from(expected);
    let new = u32::from(new);
    let found: u32;
    // SAFETY: caller guarantees `at` is 2-byte aligned with 2 valid bytes of guest memory.
    unsafe {
        asm!(
            "2:",
            "ldaxrh {found:w}, [{at}]",
            "cmp {found:w}, {exp:w}",
            "b.ne 3f",
            "stlxrh {st:w}, {new:w}, [{at}]",
            "cbnz {st:w}, 2b",
            "b 4f",
            "3:",
            "clrex",
            "4:",
            at = in(reg) at,
            exp = in(reg) exp,
            new = in(reg) new,
            found = out(reg) found,
            st = out(reg) _,
            options(nostack),
        );
    }
    found as u16
}

#[cfg(not(target_os = "macos"))]
unsafe fn cas4_llsc(at: *mut u8, expected: u32, new: u32) -> u32 {
    let found: u32;
    // SAFETY: caller guarantees `at` is 4-byte aligned with 4 valid bytes of guest memory.
    unsafe {
        asm!(
            "2:",
            "ldaxr {found:w}, [{at}]",
            "cmp {found:w}, {exp:w}",
            "b.ne 3f",
            "stlxr {st:w}, {new:w}, [{at}]",
            "cbnz {st:w}, 2b",
            "b 4f",
            "3:",
            "clrex",
            "4:",
            at = in(reg) at,
            exp = in(reg) expected,
            new = in(reg) new,
            found = out(reg) found,
            st = out(reg) _,
            options(nostack),
        );
    }
    found
}

#[cfg(not(target_os = "macos"))]
unsafe fn cas8_llsc(at: *mut u8, expected: u64, new: u64) -> u64 {
    let found: u64;
    // SAFETY: caller guarantees `at` is 8-byte aligned with 8 valid bytes of guest memory.
    unsafe {
        asm!(
            "2:",
            "ldaxr {found}, [{at}]",
            "cmp {found}, {exp}",
            "b.ne 3f",
            "stlxr {st:w}, {new}, [{at}]",
            "cbnz {st:w}, 2b",
            "b 4f",
            "3:",
            "clrex",
            "4:",
            at = in(reg) at,
            exp = in(reg) expected,
            new = in(reg) new,
            found = out(reg) found,
            st = out(reg) _,
            options(nostack),
        );
    }
    found
}

#[cfg(not(target_os = "macos"))]
unsafe fn cas16_llsc(at: *mut u8, expected: [u64; 2], new: [u64; 2]) -> [u64; 2] {
    let [el, eh] = expected;
    let [nl, nh] = new;
    let fl: u64;
    let fh: u64;
    // SAFETY: caller guarantees `at` is 16-byte aligned with 16 valid bytes of guest memory.
    unsafe {
        asm!(
            "2:",
            "ldaxp {fl}, {fh}, [{at}]",
            "cmp {fl}, {el}",
            "ccmp {fh}, {eh}, #0, eq",
            "b.ne 3f",
            "stlxp {st:w}, {nl}, {nh}, [{at}]",
            "cbnz {st:w}, 2b",
            "b 4f",
            "3:",
            "clrex",
            "4:",
            at = in(reg) at,
            el = in(reg) el,
            eh = in(reg) eh,
            nl = in(reg) nl,
            nh = in(reg) nh,
            fl = out(reg) fl,
            fh = out(reg) fh,
            st = out(reg) _,
            options(nostack),
        );
    }
    [fl, fh]
}

#[inline(always)]
unsafe fn cas1(at: *mut u8, expected: u8, new: u8) -> u8 {
    if has_lse() {
        // SAFETY: caller guarantees `at` validity; `has_lse()` confirmed FEAT_LSE.
        return unsafe { cas1_lse(at, expected, new) };
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: caller guarantees `at` validity.
    unsafe {
        cas1_llsc(at, expected, new)
    }
    #[cfg(target_os = "macos")]
    unreachable!()
}

#[inline(always)]
unsafe fn cas2(at: *mut u8, expected: u16, new: u16) -> u16 {
    if has_lse() {
        // SAFETY: caller guarantees alignment and validity; `has_lse()` confirmed FEAT_LSE.
        return unsafe { cas2_lse(at, expected, new) };
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: caller guarantees alignment and validity.
    unsafe {
        cas2_llsc(at, expected, new)
    }
    #[cfg(target_os = "macos")]
    unreachable!()
}

#[inline(always)]
unsafe fn cas4(at: *mut u8, expected: u32, new: u32) -> u32 {
    if has_lse() {
        // SAFETY: caller guarantees alignment and validity; `has_lse()` confirmed FEAT_LSE.
        return unsafe { cas4_lse(at, expected, new) };
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: caller guarantees alignment and validity.
    unsafe {
        cas4_llsc(at, expected, new)
    }
    #[cfg(target_os = "macos")]
    unreachable!()
}

#[inline(always)]
unsafe fn cas8(at: *mut u8, expected: u64, new: u64) -> u64 {
    if has_lse() {
        // SAFETY: caller guarantees alignment and validity; `has_lse()` confirmed FEAT_LSE.
        return unsafe { cas8_lse(at, expected, new) };
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: caller guarantees alignment and validity.
    unsafe {
        cas8_llsc(at, expected, new)
    }
    #[cfg(target_os = "macos")]
    unreachable!()
}

#[inline(always)]
unsafe fn cas16(at: *mut u8, expected: [u64; 2], new: [u64; 2]) -> [u64; 2] {
    if has_lse() {
        // SAFETY: caller guarantees alignment and validity; `has_lse()` confirmed FEAT_LSE.
        return unsafe { cas16_lse(at, expected, new) };
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: caller guarantees alignment and validity.
    unsafe {
        cas16_llsc(at, expected, new)
    }
    #[cfg(target_os = "macos")]
    unreachable!()
}

/// Copies `count` bytes (< 8) using 4-byte transfer when `count == 4`, else byte-by-byte.
///
/// # Safety
/// `count` bytes must be valid at `from` and `to`.
#[inline(always)]
unsafe fn copy_part(from: *const u8, to: *mut u8, count: usize) {
    if count == 4 {
        // SAFETY: caller guarantees 4 valid bytes at `from` and `to`.
        unsafe {
            asm!(
                "ldr {v:w}, [{from}]",
                "str {v:w}, [{to}]",
                v = out(reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags),
            );
        }
        return;
    }
    for n in 0..count {
        // SAFETY: caller guarantees `count` valid bytes at `from` and `to`.
        unsafe {
            asm!(
                "ldrb {v:w}, [{from}]",
                "strb {v:w}, [{to}]",
                v = out(reg) _,
                from = in(reg) from.add(n),
                to = in(reg) to.add(n),
                options(nostack, preserves_flags),
            );
        }
    }
}

/// Copies from guest memory at `at` into `out`, preserving 8-byte atomicity on aligned guest words.
///
/// # Safety
/// `at` must have at least `out.len()` valid bytes of guest main memory.
#[inline]
pub(super) unsafe fn copy_out(at: *const u8, out: &mut [u8]) {
    let len = out.len();
    if len == 0 {
        return;
    }
    let head = ((at as usize).wrapping_neg() % 8).min(len);
    let mut from = at;
    let mut to = out.as_mut_ptr();
    // SAFETY: `head <= len`, so `head` bytes are valid at `from` and `to`.
    unsafe {
        copy_part(from, to, head);
        from = from.add(head);
        to = to.add(head);
    }
    let mut words = (len - head) / 8;
    // Align `from` from 8-byte to 16-byte boundary before NEON vector loads.
    if words >= 2 && (from as usize) & 8 != 0 {
        // SAFETY: `from` is 8-byte aligned and `words >= 2`.
        unsafe {
            asm!(
                "ldr {v}, [{from}]",
                "str {v}, [{to}]",
                v = out(reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags),
            );
            from = from.add(8);
            to = to.add(8);
        }
        words -= 1;
    }
    while words >= 8 {
        // SAFETY: `from` is 16-byte aligned in guest memory and `words >= 8` (64 bytes).
        // Aligned 16-byte NEON loads preserve 8-byte atomicity on every aligned 64-bit word.
        unsafe {
            asm!(
                "ldp {a:q}, {b:q}, [{from}]",
                "ldp {c:q}, {d:q}, [{from}, #32]",
                "stp {a:q}, {b:q}, [{to}]",
                "stp {c:q}, {d:q}, [{to}, #32]",
                a = out(vreg) _,
                b = out(vreg) _,
                c = out(vreg) _,
                d = out(vreg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags),
            );
            from = from.add(64);
            to = to.add(64);
        }
        words -= 8;
    }
    while words >= 2 {
        // SAFETY: `from` is 16-byte aligned and `words >= 2` (16 bytes).
        unsafe {
            asm!(
                "ldr {a:q}, [{from}]",
                "str {a:q}, [{to}]",
                a = out(vreg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags),
            );
            from = from.add(16);
            to = to.add(16);
        }
        words -= 2;
    }
    if words == 1 {
        // SAFETY: `from` is 8-byte aligned and 8 bytes remain.
        unsafe {
            asm!(
                "ldr {v}, [{from}]",
                "str {v}, [{to}]",
                v = out(reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags),
            );
            from = from.add(8);
            to = to.add(8);
        }
    }
    let tail = (len - head) % 8;
    // SAFETY: `tail` bytes remain valid at `from` and `to`.
    unsafe {
        copy_part(from, to, tail);
        asm!("dmb ishld", options(nostack, preserves_flags));
    }
}

/// Copies `data` into guest memory at `at`, preserving 8-byte atomicity on aligned guest words.
///
/// # Safety
/// `at` must have at least `data.len()` valid bytes of guest main memory.
#[inline]
pub(super) unsafe fn copy_in(at: *mut u8, data: &[u8]) {
    let len = data.len();
    if len == 0 {
        return;
    }
    // SAFETY: Release barrier before writing to guest memory.
    unsafe { asm!("dmb ish", options(nostack, preserves_flags)) };
    let head = ((at as usize).wrapping_neg() % 8).min(len);
    let mut from = data.as_ptr();
    let mut to = at;
    // SAFETY: `head <= len`, so `head` bytes are valid at `from` and `to`.
    unsafe {
        copy_part(from, to, head);
        from = from.add(head);
        to = to.add(head);
    }
    let mut words = (len - head) / 8;
    // Align `to` from 8-byte to 16-byte boundary before NEON vector stores.
    if words >= 2 && (to as usize) & 8 != 0 {
        // SAFETY: `to` is 8-byte aligned and `words >= 2`.
        unsafe {
            asm!(
                "ldr {v}, [{from}]",
                "str {v}, [{to}]",
                v = out(reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags),
            );
            from = from.add(8);
            to = to.add(8);
        }
        words -= 1;
    }
    while words >= 8 {
        // SAFETY: `to` is 16-byte aligned in guest memory and `words >= 8` (64 bytes).
        // Aligned 16-byte NEON stores preserve 8-byte atomicity on every aligned 64-bit word.
        unsafe {
            asm!(
                "ldp {a:q}, {b:q}, [{from}]",
                "ldp {c:q}, {d:q}, [{from}, #32]",
                "stp {a:q}, {b:q}, [{to}]",
                "stp {c:q}, {d:q}, [{to}, #32]",
                a = out(vreg) _,
                b = out(vreg) _,
                c = out(vreg) _,
                d = out(vreg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags),
            );
            from = from.add(64);
            to = to.add(64);
        }
        words -= 8;
    }
    while words >= 2 {
        // SAFETY: `to` is 16-byte aligned and `words >= 2` (16 bytes).
        unsafe {
            asm!(
                "ldr {a:q}, [{from}]",
                "str {a:q}, [{to}]",
                a = out(vreg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags),
            );
            from = from.add(16);
            to = to.add(16);
        }
        words -= 2;
    }
    if words == 1 {
        // SAFETY: `to` is 8-byte aligned and 8 bytes remain.
        unsafe {
            asm!(
                "ldr {v}, [{from}]",
                "str {v}, [{to}]",
                v = out(reg) _,
                from = in(reg) from,
                to = in(reg) to,
                options(nostack, preserves_flags),
            );
            from = from.add(8);
            to = to.add(8);
        }
    }
    let tail = (len - head) % 8;
    // SAFETY: `tail` bytes remain valid at `from` and `to`.
    unsafe { copy_part(from, to, tail) };
}

/// Compares up to 15 bytes between guest memory at `at` and host bytes at `data`.
///
/// # Safety
/// `count < 16` and `count` bytes must be readable at `at` and `data`.
#[inline(always)]
unsafe fn matches_small(mut at: *const u8, mut data: *const u8, mut count: usize) -> bool {
    if count >= 8 {
        // SAFETY: `count >= 8`, so 8 bytes are readable at `at` and `data`.
        let g = unsafe { load_word_unaligned(at) };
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

/// Compares `data` against guest memory at `at` using NEON SIMD loads from guest memory.
///
/// # Safety
/// `at` must have at least `data.len()` valid bytes of guest main memory.
#[inline]
pub(super) unsafe fn matches_guest(at: *const u8, data: &[u8]) -> bool {
    let len = data.len();
    if len == 0 {
        return true;
    }
    let h_base = data.as_ptr();
    if len >= 8 {
        // Fast first-word reject before aligning for NEON.
        // SAFETY: `len >= 8`, so 8 bytes are readable at `at` and `h_base`.
        let g0 = unsafe { load_word_unaligned(at) };
        // SAFETY: `len >= 8`, so 8 bytes are readable at `h_base`.
        let h0 = unsafe { h_base.cast::<u64>().read_unaligned() };
        if g0 != h0 {
            return false;
        }
        if len == 8 {
            // SAFETY: Acquire barrier after guest memory read.
            unsafe { asm!("dmb ishld", options(nostack, preserves_flags)) };
            return true;
        }
    }
    if len < 16 {
        // SAFETY: `len < 16` bytes are readable at `at` and `h_base`.
        let eq = unsafe { matches_small(at, h_base, len) };
        // SAFETY: Acquire barrier after guest memory read.
        unsafe { asm!("dmb ishld", options(nostack, preserves_flags)) };
        return eq;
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
    while rem >= 64 {
        let ok: u32;
        // SAFETY: `g` is 16-byte aligned in guest memory and `rem >= 64`.
        unsafe {
            asm!(
                "ldp {a:q}, {b:q}, [{g}]",
                "ldp {c:q}, {d:q}, [{g}, #32]",
                "ldp {e:q}, {f:q}, [{h}]",
                "ldp {k:q}, {m:q}, [{h}, #32]",
                "cmeq {a:v}.16b, {a:v}.16b, {e:v}.16b",
                "cmeq {b:v}.16b, {b:v}.16b, {f:v}.16b",
                "cmeq {c:v}.16b, {c:v}.16b, {k:v}.16b",
                "cmeq {d:v}.16b, {d:v}.16b, {m:v}.16b",
                "and {a:v}.16b, {a:v}.16b, {b:v}.16b",
                "and {c:v}.16b, {c:v}.16b, {d:v}.16b",
                "and {a:v}.16b, {a:v}.16b, {c:v}.16b",
                "uminv {a:b}, {a:v}.16b",
                "umov {ok:w}, {a:v}.b[0]",
                a = out(vreg) _,
                b = out(vreg) _,
                c = out(vreg) _,
                d = out(vreg) _,
                e = out(vreg) _,
                f = out(vreg) _,
                k = out(vreg) _,
                m = out(vreg) _,
                ok = out(reg) ok,
                g = in(reg) g,
                h = in(reg) h,
                options(nostack, preserves_flags),
            );
            g = g.add(64);
            h = h.add(64);
        }
        if ok != 0xff {
            return false;
        }
        rem -= 64;
    }
    while rem >= 16 {
        let ok: u32;
        // SAFETY: `g` is 16-byte aligned and `rem >= 16`.
        unsafe {
            asm!(
                "ldr {a:q}, [{g}]",
                "ldr {b:q}, [{h}]",
                "cmeq {a:v}.16b, {a:v}.16b, {b:v}.16b",
                "uminv {a:b}, {a:v}.16b",
                "umov {ok:w}, {a:v}.b[0]",
                a = out(vreg) _,
                b = out(vreg) _,
                ok = out(reg) ok,
                g = in(reg) g,
                h = in(reg) h,
                options(nostack, preserves_flags),
            );
            g = g.add(16);
            h = h.add(16);
        }
        if ok != 0xff {
            return false;
        }
        rem -= 16;
    }
    // SAFETY: `rem < 16` bytes remain readable at `g` and `h`.
    let eq = unsafe { matches_small(g, h, rem) };
    // SAFETY: Acquire barrier after guest memory read.
    unsafe { asm!("dmb ishld", options(nostack, preserves_flags)) };
    eq
}

/// Fills `size` bytes of guest memory at `at` with `byte`.
///
/// # Safety
/// `at` must have at least `size` valid bytes of guest main memory.
pub(super) unsafe fn fill(mut at: *mut u8, mut rem: usize, byte: u8) {
    if rem == 0 {
        return;
    }
    // SAFETY: Release barrier before writing to guest memory.
    unsafe { asm!("dmb ish", options(nostack, preserves_flags)) };
    let b = u32::from(byte);
    let head = ((at as usize).wrapping_neg() & 15).min(rem);
    for _ in 0..head {
        // SAFETY: `head <= rem`, so `at` is valid.
        unsafe {
            asm!(
                "strb {b:w}, [{at}], #1",
                b = in(reg) b,
                at = inout(reg) at,
                options(nostack, preserves_flags),
            );
        }
    }
    rem -= head;
    if rem >= 64 {
        let chunks = rem / 64;
        // SAFETY: `at` is 16-byte aligned and `chunks * 64 <= rem` bytes are valid.
        unsafe {
            asm!(
                "dup {v:v}.16b, {b:w}",
                "2:",
                "stp {v:q}, {v:q}, [{at}], #32",
                "stp {v:q}, {v:q}, [{at}], #32",
                "subs {chunks}, {chunks}, #1",
                "b.ne 2b",
                b = in(reg) b,
                v = out(vreg) _,
                at = inout(reg) at,
                chunks = inout(reg) chunks => _,
                options(nostack),
            );
        }
        rem %= 64;
    }
    if rem >= 16 {
        let chunks = rem / 16;
        // SAFETY: `at` is 16-byte aligned and `chunks * 16 <= rem` bytes are valid.
        unsafe {
            asm!(
                "dup {v:v}.16b, {b:w}",
                "2:",
                "str {v:q}, [{at}], #16",
                "subs {chunks}, {chunks}, #1",
                "b.ne 2b",
                b = in(reg) b,
                v = out(vreg) _,
                at = inout(reg) at,
                chunks = inout(reg) chunks => _,
                options(nostack),
            );
        }
        rem %= 16;
    }
    for _ in 0..rem {
        // SAFETY: `rem` trailing bytes remain valid at `at`.
        unsafe {
            asm!(
                "strb {b:w}, [{at}], #1",
                b = in(reg) b,
                at = inout(reg) at,
                options(nostack, preserves_flags),
            );
        }
    }
}
