//! `video_core/buffer_cache/uniform_stream_reuse` (.h) (upstream reference).
//!
//! Each slot caches the direct host pointer to its 4 KiB guest page (`cached_host_serial`,
//! `cached_page`, `cached_page_ptr`) so single-page and contiguous two-page uniform binds compare
//! and copy directly from host-mapped guest RAM without copying into `scratch` or re-walking
//! `DeviceRanges`.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicU8, Ordering};

use super::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::renderer_vulkan::vk_buffer_cache::{Runtime, StreamUniformRef};
use crate::renderer_vulkan::vk_update_descriptor::DescriptorUpdateEntry;

/// Bit 63 in `DeferredStreamUniform::device_addr`: low 31 bits are an offset into `RenderInlineRing`.
pub const DEFERRED_INLINE_BIT: u64 = 1u64 << 63;
/// Bit 62 in `DeferredStreamUniform::device_addr`: reuse this `(channel, stage, slot)`'s previous
/// `StreamUniformRef` on `GPURender` without copying through `RenderInlineRing`; low 62 bits hold
/// the real `DAddr` as a safe fallback if the previous allocation is no longer live.
pub const DEFERRED_KEEP_BIT: u64 = 1u64 << 62;
/// Mask for the fallback `DAddr` stored alongside `DEFERRED_KEEP_BIT`.
pub const DEFERRED_ADDR_MASK: u64 = (1u64 << 62) - 1;

/// A clean, non-stream-written small uniform buffer bind deferred from `GPUBack` to `GPURender`.
/// Carries only the inline-ring / keep / range descriptor (zero staging-pool work on `GPUBack`).
#[derive(Clone, Copy, Debug, Default)]
pub struct DeferredStreamUniform {
    /// When bit 63 is set, low 31 bits are an offset into `RenderInlineRing`; when bit 62 is set,
    /// reuse the slot's previous `StreamUniformRef` (low 62 bits hold the fallback `DAddr`);
    /// otherwise a guest device address (`DAddr`).
    pub device_addr: u64,
    /// Guest payload byte count (`<= 16384`).
    pub size: u16,
    /// Host allocation size (`>= size`, `< 65536`).
    pub bound_size: u16,
    /// Index in `BackHalf::entries` reserved for this uniform buffer descriptor.
    pub entry_index: u16,
    pub stage: u8,
    pub slot: u8,
}

const _: () = assert!(size_of::<DeferredStreamUniform>() == 16);

static REUSE_STATE: AtomicU8 = AtomicU8::new(0);

#[cold]
#[inline(never)]
fn init_uniform_stream_reuse() -> bool {
    let enabled = !std::env::var("NX2EMU_UBOREUSE").is_ok_and(|value| value.starts_with('0'));
    REUSE_STATE.store(if enabled { 2 } else { 1 }, Ordering::Relaxed);
    enabled
}

/// NX2EMU_UBOREUSE=0 turns the reuse off (every small uniform buffer is copied, as before).
#[inline(always)]
#[must_use]
pub fn uniform_stream_reuse_enabled() -> bool {
    match REUSE_STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_uniform_stream_reuse(),
    }
}

/// `BufferCache`'s DEFAULT_SKIP_CACHE_SIZE
pub const MAX_BYTES: u32 = 4096;
/// Maximum padded host allocation size supported by stream uniform reuse.
pub const MAX_BOUND_BYTES: u32 = 0x1_0000;
pub const NUM_STAGES: usize = 5;
/// Maxwell constant buffers per stage
pub const NUM_SLOTS: usize = 18;
/// After this many binds in a row with other bytes than the slot's last, the slot's next direct
/// burst skips the compare, backing off from `DIRECT_BINDS` up to `DIRECT_BINDS_MAX` on consecutive
/// miss streaks until a reuse hit resets it.
pub const MISS_STREAK: u16 = 3;
pub const DIRECT_BINDS: u16 = 128;
pub const DIRECT_BINDS_MAX: u16 = 1024;

pub struct Slot {
    pub ref_: StreamUniformRef,
    pub tick: u64,
    /// Where `bytes` were last read
    pub device_addr: u64,
    pub cached_host_serial: u64,
    pub cached_page: u64,
    /// Direct host pointer to the start of `cached_page` in guest `PhysicalMemory`, or null.
    pub cached_page_ptr: *const u8,
    /// 0: nothing streamed yet (guest byte count)
    pub size: u32,
    /// Host stream allocation size (`>= size`)
    pub bound_size: u32,
    /// Binds in a row whose bytes differed from the slot's last
    pub misses: u16,
    /// Binds left that copy without comparing
    pub direct: u16,
    pub direct_cap: u16,
    /// Pre-formatted `DescriptorUpdateEntry` for `ref_` at `bound_size` when `cached_entry_mode != 0`.
    pub cached_entry: DescriptorUpdateEntry,
    /// `0` = invalid, `1` = buffer info, `2` = descriptor buffer address, `3` = bindless BDA.
    pub cached_entry_mode: u8,
    pub bytes: Box<[u8]>,
}

// SAFETY: `cached_page_ptr` points into the immutable host mapping of `PhysicalMemory`, which
// outlives `BufferCache` and is never moved across threads independently of `PhysicalMemory`.
unsafe impl Send for Slot {}

pub struct UniformStreamReuse {
    pub slots: [[Slot; NUM_SLOTS]; NUM_STAGES],
    pub scratch: Box<[u8]>,
}

impl Default for UniformStreamReuse {
    fn default() -> Self {
        let bytes = || vec![0; MAX_BYTES as usize].into_boxed_slice();
        let slot = |_| Slot {
            ref_: StreamUniformRef::default(),
            tick: 0,
            device_addr: 0,
            cached_host_serial: 0,
            cached_page: 0,
            cached_page_ptr: std::ptr::null(),
            size: 0,
            bound_size: 0,
            misses: 0,
            direct: 0,
            direct_cap: DIRECT_BINDS,
            cached_entry: DescriptorUpdateEntry {
                buffer: ash::vk::DescriptorBufferInfo::default(),
            },
            cached_entry_mode: 0,
            bytes: bytes(),
        };
        Self {
            slots: std::array::from_fn(|_| std::array::from_fn(slot)),
            scratch: bytes(),
        }
    }
}

impl UniformStreamReuse {
    pub fn reset(&mut self) {
        for slot in self.slots.iter_mut().flatten() {
            slot.size = 0;
            slot.bound_size = 0;
            slot.tick = 0;
            slot.cached_host_serial = 0;
            slot.cached_page = 0;
            slot.cached_page_ptr = std::ptr::null();
            slot.misses = 0;
            slot.direct = 0;
            slot.direct_cap = DIRECT_BINDS;
            slot.cached_entry_mode = 0;
        }
    }
}

/// The upstream reference `uniform_reuse_detail::SmallBytesEqual` (`uniform_stream_reuse.h:131-189`).
///
/// Compares `size` bytes at `a` (host buffer) and `b` (direct guest RAM pointer) using unaligned
/// SIMD/raw loads without materializing a Rust slice reference to guest memory.
///
/// # Safety
/// Both `a` and `b` must be readable for `size` bytes.
#[inline]
pub unsafe fn small_bytes_equal(a: *const u8, b: *const u8, size: usize) -> bool {
    if size >= 8 {
        // SAFETY: `size >= 8`, so 8 bytes are readable at `a` and `b`.
        let (x0, y0) =
            unsafe { (a.cast::<u64>().read_unaligned(), b.cast::<u64>().read_unaligned()) };
        if x0 != y0 {
            return false;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{
            __m128i, _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8,
        };
        if size >= 32 {
            let mut off = 0usize;
            while off + 32 < size {
                // SAFETY: `off + 32 < size`, so `[off..off + 32)` is in bounds for `a` and `b`.
                let mask = unsafe {
                    let va0 = _mm_loadu_si128(a.add(off).cast::<__m128i>());
                    let vb0 = _mm_loadu_si128(b.add(off).cast::<__m128i>());
                    let va1 = _mm_loadu_si128(a.add(off + 16).cast::<__m128i>());
                    let vb1 = _mm_loadu_si128(b.add(off + 16).cast::<__m128i>());
                    let eq = _mm_and_si128(_mm_cmpeq_epi8(va0, vb0), _mm_cmpeq_epi8(va1, vb1));
                    _mm_movemask_epi8(eq)
                };
                if mask != 0xFFFF {
                    return false;
                }
                off += 32;
            }
            // SAFETY: `size >= 32`, so the trailing 32 bytes are in bounds for `a` and `b`.
            let mask = unsafe {
                let va0 = _mm_loadu_si128(a.add(size - 32).cast::<__m128i>());
                let vb0 = _mm_loadu_si128(b.add(size - 32).cast::<__m128i>());
                let va1 = _mm_loadu_si128(a.add(size - 16).cast::<__m128i>());
                let vb1 = _mm_loadu_si128(b.add(size - 16).cast::<__m128i>());
                let eq = _mm_and_si128(_mm_cmpeq_epi8(va0, vb0), _mm_cmpeq_epi8(va1, vb1));
                _mm_movemask_epi8(eq)
            };
            return mask == 0xFFFF;
        }
        if size >= 16 {
            // SAFETY: `size >= 16`, so leading and trailing 16-byte chunks are in bounds.
            let mask = unsafe {
                let va0 = _mm_loadu_si128(a.cast::<__m128i>());
                let vb0 = _mm_loadu_si128(b.cast::<__m128i>());
                let va1 = _mm_loadu_si128(a.add(size - 16).cast::<__m128i>());
                let vb1 = _mm_loadu_si128(b.add(size - 16).cast::<__m128i>());
                let eq = _mm_and_si128(_mm_cmpeq_epi8(va0, vb0), _mm_cmpeq_epi8(va1, vb1));
                _mm_movemask_epi8(eq)
            };
            return mask == 0xFFFF;
        }
    }
    if size >= 8 {
        // SAFETY: `size >= 8`, so the trailing 8 bytes are in bounds.
        let (x1, y1) = unsafe {
            (
                a.add(size - 8).cast::<u64>().read_unaligned(),
                b.add(size - 8).cast::<u64>().read_unaligned(),
            )
        };
        return x1 == y1;
    }
    for i in 0..size {
        // SAFETY: `i < size`.
        if unsafe { *a.add(i) != *b.add(i) } {
            return false;
        }
    }
    true
}

/// The upstream reference `uniform_reuse_detail::SmallBytesCopy` (`uniform_stream_reuse.h:191-237`).
///
/// Copies `size` bytes from `src` (direct guest RAM pointer) into `dst` (host/staging buffer)
/// using unaligned SIMD/raw operations without materializing a Rust slice reference to guest memory.
///
/// # Safety
/// `src` must be readable for `size` bytes, `dst` must be writable for `size` bytes, and the
/// ranges must not overlap.
#[inline]
pub unsafe fn small_bytes_copy(dst: *mut u8, src: *const u8, size: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128};
        if size >= 32 {
            let mut off = 0usize;
            while off + 32 < size {
                // SAFETY: `off + 32 < size`, so `[off..off + 32)` is in bounds for `src` and `dst`.
                unsafe {
                    let v0 = _mm_loadu_si128(src.add(off).cast::<__m128i>());
                    let v1 = _mm_loadu_si128(src.add(off + 16).cast::<__m128i>());
                    _mm_storeu_si128(dst.add(off).cast::<__m128i>(), v0);
                    _mm_storeu_si128(dst.add(off + 16).cast::<__m128i>(), v1);
                }
                off += 32;
            }
            // SAFETY: `size >= 32`, so the trailing 32 bytes are in bounds.
            unsafe {
                let v0 = _mm_loadu_si128(src.add(size - 32).cast::<__m128i>());
                let v1 = _mm_loadu_si128(src.add(size - 16).cast::<__m128i>());
                _mm_storeu_si128(dst.add(size - 32).cast::<__m128i>(), v0);
                _mm_storeu_si128(dst.add(size - 16).cast::<__m128i>(), v1);
            }
            return;
        }
        if size >= 16 {
            // SAFETY: `size >= 16`, so leading and trailing 16-byte chunks are in bounds.
            unsafe {
                let v0 = _mm_loadu_si128(src.cast::<__m128i>());
                let v1 = _mm_loadu_si128(src.add(size - 16).cast::<__m128i>());
                _mm_storeu_si128(dst.cast::<__m128i>(), v0);
                _mm_storeu_si128(dst.add(size - 16).cast::<__m128i>(), v1);
            }
            return;
        }
    }
    if size >= 8 {
        // SAFETY: `size >= 8`, so leading and trailing 8-byte words are in bounds.
        unsafe {
            let a = src.cast::<u64>().read_unaligned();
            let b = src.add(size - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(a);
            dst.add(size - 8).cast::<u64>().write_unaligned(b);
        }
        return;
    }
    if size >= 4 {
        // SAFETY: `size >= 4`, so leading and trailing 4-byte words are in bounds.
        unsafe {
            let a = src.cast::<u32>().read_unaligned();
            let b = src.add(size - 4).cast::<u32>().read_unaligned();
            dst.cast::<u32>().write_unaligned(a);
            dst.add(size - 4).cast::<u32>().write_unaligned(b);
        }
        return;
    }
    for i in 0..size {
        // SAFETY: `i < size`.
        unsafe {
            *dst.add(i) = *src.add(i);
        }
    }
}

const fn qualifies(stage: usize, index: u32, size: u32, bound_size: u32) -> bool {
    size != 0
        && size <= MAX_BYTES
        && bound_size >= size
        && bound_size <= MAX_BOUND_BYTES
        && stage < NUM_STAGES
        && (index as usize) < NUM_SLOTS
}

pub const fn slot_size_compatible(slot: &Slot, size: u32, bound_size: u32) -> bool {
    if bound_size > size {
        slot.size == size && slot.bound_size >= bound_size
    } else {
        slot.size >= size && slot.bound_size >= bound_size
    }
}

/// Resolves `device_addr..device_addr+size` to a direct host pointer in `PhysicalMemory`,
/// using the per-slot 4 KiB page pointer cache (`cached_host_serial`, `cached_page`,
/// `cached_page_ptr`) matching upstream `BindUniformSlotReusing` (`uniform_stream_reuse.h:254-267`).
#[inline(always)]
pub(crate) fn resolve_direct_ptr_with_serial(
    slot: &mut Slot,
    device_memory: &MaxwellDeviceMemoryManager,
    device_addr: u64,
    size: u32,
    host_serial: u64,
) -> *const u8 {
    const PAGE_SIZE: u64 = 0x1000;
    let page_off = device_addr & (PAGE_SIZE - 1);
    let page = device_addr & !(PAGE_SIZE - 1);
    if host_serial != 0
        && page_off + u64::from(size) <= PAGE_SIZE
        && slot.cached_host_serial == host_serial
        && slot.cached_page == page
        && !slot.cached_page_ptr.is_null()
    {
        // SAFETY: `cached_page_ptr` points to the start of a valid 4 KiB page and
        // `page_off + size <= PAGE_SIZE`.
        return unsafe { slot.cached_page_ptr.add(page_off as usize) };
    }
    if page_off + u64::from(size) <= PAGE_SIZE {
        if let Some(page_ptr) = device_memory.get_direct_page_ptr(page) {
            if host_serial != 0 {
                slot.cached_host_serial = host_serial;
                slot.cached_page = page;
                slot.cached_page_ptr = page_ptr;
            }
            // SAFETY: `page_ptr` covers a full 4 KiB page and `page_off + size <= PAGE_SIZE`.
            return unsafe { page_ptr.add(page_off as usize) };
        }
        return std::ptr::null();
    }
    device_memory.get_direct_ptr(device_addr, size as usize).unwrap_or(std::ptr::null())
}

#[inline(always)]
pub(crate) fn resolve_direct_ptr(
    slot: &mut Slot,
    device_memory: &MaxwellDeviceMemoryManager,
    device_addr: u64,
    size: u32,
) -> *const u8 {
    resolve_direct_ptr_with_serial(
        slot,
        device_memory,
        device_addr,
        size,
        device_memory.translation_generation(),
    )
}

#[must_use]
pub fn stream_uniform_slot_alive(
    runtime: &Runtime<'_>,
    reference: &StreamUniformRef,
    tick: u64,
) -> bool {
    runtime.is_stream_uniform_alive(reference) || tick == runtime.current_tick()
}

/// Starts a burst of binds that copy without comparing, after `MISS_STREAK` misses.
fn note_miss(slot: &mut Slot, enter_direct: bool) {
    if !enter_direct {
        slot.misses += 1;
    }
    if enter_direct || slot.misses >= MISS_STREAK {
        slot.misses = 0;
        slot.direct = slot.direct_cap;
        if slot.direct_cap < DIRECT_BINDS_MAX {
            slot.direct_cap = (slot.direct_cap * 2).min(DIRECT_BINDS_MAX);
        }
    }
}

/// Binds the small uniform buffer at `device_addr` for (stage, cbuf `index`) through the stream
/// buffer, reusing the slot's previous allocation when the bytes and the command buffer are the
/// same. Returns false (nothing bound) when the buffer does not qualify, so the caller binds it
/// the classic way.
#[expect(clippy::too_many_arguments)]
#[must_use]
pub fn bind_small_uniform_reusing(
    reuse: &mut UniformStreamReuse,
    runtime: &mut Runtime<'_>,
    device_memory: &MaxwellDeviceMemoryManager,
    stage: usize,
    index: u32,
    binding_index: u32,
    device_addr: u64,
    size: u32,
    bound_size: u32,
    verify_keeps: bool,
    kept_size: Option<&mut u32>,
) -> bool {
    if !qualifies(stage, index, size, bound_size) {
        return false;
    }
    if let Some(kept_size) = kept_size {
        *kept_size = size;
    }
    let slot = &mut reuse.slots[stage][index as usize];
    let bytes = size as usize;
    let direct_ptr = resolve_direct_ptr(slot, device_memory, device_addr, size);
    if slot.direct != 0 {
        // Keeps use the allocation, not its CPU copy. The next comparison and the verifier still
        // need the previous bind's bytes. Never read back from the mapped memory.
        slot.direct -= 1;
        let snapshot = slot.direct == 0 || verify_keeps;
        if snapshot {
            if !direct_ptr.is_null() {
                // SAFETY: `direct_ptr` is valid for `bytes` in guest RAM and `slot.bytes` is at
                // least `MAX_BYTES >= bytes`.
                unsafe { small_bytes_copy(slot.bytes.as_mut_ptr(), direct_ptr, bytes) };
            } else {
                device_memory.read_block_unsafe(device_addr, &mut slot.bytes[..bytes]);
            }
        }
        slot.device_addr = device_addr;
        slot.size = size;
        slot.bound_size = bound_size;
        let span = runtime.bind_mapped_uniform_buffer(stage, binding_index, bound_size);
        if !direct_ptr.is_null() {
            // SAFETY: `direct_ptr` is valid for `bytes` and `span` has `bound_size >= bytes`.
            unsafe { small_bytes_copy(span.as_mut_ptr(), direct_ptr, bytes) };
        } else if snapshot {
            // SAFETY: `slot.bytes` and `span` do not overlap and both hold at least `bytes`.
            unsafe { small_bytes_copy(span.as_mut_ptr(), slot.bytes.as_ptr(), bytes) };
        } else {
            device_memory.read_block_unsafe(device_addr, &mut span[..bytes]);
        }
        if bound_size > size {
            span[bytes..].fill(0);
        }
        slot.ref_ = runtime.last_stream_uniform_ref();
        slot.tick = runtime.current_tick();
        return true;
    }

    if !direct_ptr.is_null() {
        // SAFETY: `direct_ptr` and `slot.bytes` are valid for `bytes`.
        let same_bytes = slot_size_compatible(slot, size, bound_size)
            && unsafe { small_bytes_equal(slot.bytes.as_ptr(), direct_ptr, bytes) };
        if same_bytes && stream_uniform_slot_alive(runtime, &slot.ref_, slot.tick) {
            slot.misses = 0;
            slot.direct_cap = DIRECT_BINDS;
            if slot.device_addr != device_addr {
                slot.device_addr = device_addr;
                slot.size = size;
            }
            runtime.rebind_stream_uniform(&slot.ref_, bound_size);
            return true;
        }
        let enter_direct = !same_bytes && !verify_keeps && slot.misses + 1 >= MISS_STREAK;
        if !same_bytes && !enter_direct {
            // SAFETY: `direct_ptr` is valid for `bytes` and `slot.bytes` holds at least `bytes`.
            unsafe { small_bytes_copy(slot.bytes.as_mut_ptr(), direct_ptr, bytes) };
        }
        let span = runtime.bind_mapped_uniform_buffer(stage, binding_index, bound_size);
        // SAFETY: `direct_ptr` is valid for `bytes` and `span` holds `bound_size >= bytes`.
        unsafe { small_bytes_copy(span.as_mut_ptr(), direct_ptr, bytes) };
        if bound_size > size {
            span[bytes..].fill(0);
        }
        slot.ref_ = runtime.last_stream_uniform_ref();
        slot.tick = runtime.current_tick();
        slot.device_addr = device_addr;
        slot.size = size;
        slot.bound_size = bound_size;
        if same_bytes {
            slot.misses = 0;
            slot.direct_cap = DIRECT_BINDS;
        } else {
            note_miss(slot, enter_direct);
        }
        return true;
    }

    let scratch = &mut reuse.scratch[..bytes];
    device_memory.read_block_unsafe(device_addr, scratch);

    let same_bytes =
        slot_size_compatible(slot, size, bound_size) && slot.bytes[..bytes] == *scratch;
    if same_bytes && stream_uniform_slot_alive(runtime, &slot.ref_, slot.tick) {
        slot.misses = 0;
        slot.direct_cap = DIRECT_BINDS;
        if slot.device_addr != device_addr {
            slot.device_addr = device_addr;
            slot.size = size;
        }
        runtime.rebind_stream_uniform(&slot.ref_, bound_size);
        return true;
    }
    let span = runtime.bind_mapped_uniform_buffer(stage, binding_index, bound_size);
    span[..bytes].copy_from_slice(scratch);
    if bound_size > size {
        span[bytes..].fill(0);
    }
    slot.ref_ = runtime.last_stream_uniform_ref();
    // After the allocation: the tick the stream region is tagged with is the one current now.
    slot.tick = runtime.current_tick();
    slot.device_addr = device_addr;
    slot.size = size;
    slot.bound_size = bound_size;
    if same_bytes {
        slot.misses = 0;
        slot.direct_cap = DIRECT_BINDS;
    } else {
        let enter_direct = !verify_keeps && slot.misses + 1 >= MISS_STREAK;
        if !enter_direct {
            slot.bytes[..bytes].copy_from_slice(scratch);
        }
        note_miss(slot, enter_direct);
    }
    true
}

/// Whether `rebind_kept_uniform` binds the slot's last allocation again for this range: the slot's
/// last bind read the same range (or a larger prefix of it) in the command buffer that is current.
#[must_use]
pub fn kept_uniform_matches(
    reuse: &UniformStreamReuse,
    runtime: &Runtime<'_>,
    stage: usize,
    index: u32,
    device_addr: u64,
    size: u32,
    bound_size: u32,
) -> bool {
    if !qualifies(stage, index, size, bound_size) {
        return false;
    }
    let slot = &reuse.slots[stage][index as usize];
    slot_size_compatible(slot, size, bound_size)
        && slot.device_addr == device_addr
        && stream_uniform_slot_alive(runtime, &slot.ref_, slot.tick)
}

/// Uniform keeps: binds the slot's last allocation again without reading guest memory, when that
/// bind read the same range (or a larger prefix) in this command buffer.
#[must_use]
pub fn rebind_kept_uniform(
    reuse: &UniformStreamReuse,
    runtime: &mut Runtime<'_>,
    stage: usize,
    index: u32,
    device_addr: u64,
    size: u32,
    bound_size: u32,
) -> bool {
    if !kept_uniform_matches(reuse, runtime, stage, index, device_addr, size, bound_size) {
        return false;
    }
    runtime.rebind_stream_uniform(&reuse.slots[stage][index as usize].ref_, bound_size);
    true
}

/// NX2EMU_UBO_KEEP_VERIFY: whether guest memory still holds the bytes the slot's last bind read
/// from the range `rebind_kept_uniform` would reuse, with `verify_keeps` enabled.
#[must_use]
pub fn kept_uniform_holds(
    reuse: &mut UniformStreamReuse,
    device_memory: &MaxwellDeviceMemoryManager,
    stage: usize,
    index: u32,
    device_addr: u64,
    size: u32,
    bound_size: u32,
) -> bool {
    if !qualifies(stage, index, size, bound_size) {
        return false;
    }
    let slot = &reuse.slots[stage][index as usize];
    if !slot_size_compatible(slot, size, bound_size) || slot.device_addr != device_addr {
        return false;
    }
    let bytes = size as usize;
    if let Some(direct) = device_memory.get_direct_ptr(device_addr, bytes) {
        // SAFETY: `direct` and `slot.bytes` are valid for `bytes`.
        return unsafe { small_bytes_equal(slot.bytes.as_ptr(), direct, bytes) };
    }
    device_memory.read_block_unsafe(device_addr, &mut reuse.scratch[..bytes]);
    slot.bytes[..bytes] == reuse.scratch[..bytes]
}
