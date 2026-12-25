//! `video_core/buffer_cache/uniform_stream_reuse` (.h) of Lichii.
//!
//! Each slot caches the physical page translation (`cached_host_serial`, `cached_page`,
//! `cached_paddr`) so single-page uniform binds compare directly against guest `PhysicalMemory`
//! (`matches()`) without copying into `scratch` or re-walking `DeviceRanges`.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::OnceLock;

use nx2_types::PAddr;

use super::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::renderer_vulkan::vk_buffer_cache::{Runtime, StreamUniformRef};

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
    /// Guest payload byte count.
    pub size: u32,
    /// Host allocation size (`>= size`; equals `shader_size` when bindless zero-padded).
    pub bound_size: u32,
    /// Index in `BackHalf::entries` reserved for this uniform buffer descriptor.
    pub entry_index: u16,
    pub stage: u8,
    pub slot: u8,
}

/// EDEN_NX2_UBOREUSE=0 turns the reuse off (every small uniform buffer is copied, as before).
#[must_use]
pub fn uniform_stream_reuse_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("EDEN_NX2_UBOREUSE").is_ok_and(|value| value.starts_with('0'))
    })
}

/// `BufferCache`'s DEFAULT_SKIP_CACHE_SIZE
pub const MAX_BYTES: u32 = 4096;
/// Maximum padded host allocation size supported by bindless-BDA zero-padding reuse.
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
    pub cached_paddr: PAddr,
    pub has_cached_page: bool,
    /// 0: nothing streamed yet (guest byte count)
    pub size: u32,
    /// Host stream allocation size (`>= size`; equals `shader_size` when bindless zero-padded)
    pub bound_size: u32,
    /// Binds in a row whose bytes differed from the slot's last
    pub misses: u16,
    /// Binds left that copy without comparing
    pub direct: u16,
    pub direct_cap: u16,
    pub bytes: Box<[u8]>,
}

pub struct UniformStreamReuse {
    pub slots: Vec<[Slot; NUM_SLOTS]>,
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
            cached_paddr: PAddr(0),
            has_cached_page: false,
            size: 0,
            bound_size: 0,
            misses: 0,
            direct: 0,
            direct_cap: DIRECT_BINDS,
            bytes: bytes(),
        };
        Self {
            slots: (0..NUM_STAGES).map(|_| std::array::from_fn(slot)).collect(),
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
            slot.has_cached_page = false;
            slot.misses = 0;
            slot.direct = 0;
            slot.direct_cap = DIRECT_BINDS;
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
        // Bindless zero-padded bind: bytes `[size..bound_size]` must be guaranteed zero, so the
        // previous allocation must have written exactly `size` guest bytes and zero-padded at
        // least up to `bound_size`.
        slot.size == size && slot.bound_size >= bound_size
    } else {
        slot.size >= size && slot.bound_size >= bound_size
    }
}

/// Resolves `device_addr..device_addr+size` to a contiguous physical address in `PhysicalMemory`,
/// using the per-slot 4 KiB page cache when the translation generation and page match.
#[inline]
fn resolve_direct_paddr(
    slot: &mut Slot,
    device_memory: &MaxwellDeviceMemoryManager,
    device_addr: u64,
    size: u32,
) -> Option<PAddr> {
    const PAGE_SIZE: u64 = 0x1000;
    let page_off = device_addr & (PAGE_SIZE - 1);
    let page = device_addr & !(PAGE_SIZE - 1);
    let host_serial = device_memory.translation_generation();
    if page_off + u64::from(size) <= PAGE_SIZE {
        if slot.has_cached_page
            && slot.cached_host_serial == host_serial
            && slot.cached_page == page
        {
            return Some(PAddr(slot.cached_paddr.0 + page_off));
        }
        if let Some(paddr) = device_memory.get_pointer(page)
            && device_memory.physical().contains(paddr, PAGE_SIZE)
        {
            slot.cached_host_serial = host_serial;
            slot.cached_page = page;
            slot.cached_paddr = paddr;
            slot.has_cached_page = true;
            return Some(PAddr(paddr.0 + page_off));
        }
        return None;
    }
    if let Some(p0) = device_memory.get_pointer(device_addr) {
        let first_chunk = PAGE_SIZE - page_off;
        if u64::from(size) - first_chunk <= PAGE_SIZE
            && device_memory.get_pointer(device_addr + first_chunk)
                == Some(PAddr(p0.0 + first_chunk))
            && device_memory.physical().contains(p0, u64::from(size))
        {
            return Some(p0);
        }
    }
    None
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
/// same. When `bound_size > size` (bindless-BDA padding), allocates `bound_size` bytes and
/// zero-fills `[size..bound_size]`, keeping reuse and uniform-keep working. Returns false (nothing
/// bound) when the buffer does not qualify, so the caller binds it the classic way.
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
    let direct_paddr = resolve_direct_paddr(slot, device_memory, device_addr, size);
    if slot.direct != 0 {
        // Keeps use the allocation, not its CPU copy. The next comparison and the verifier still
        // need the previous bind's bytes. Never read back from the mapped memory.
        slot.direct -= 1;
        let snapshot = slot.direct == 0 || verify_keeps;
        if snapshot {
            if let Some(paddr) = direct_paddr {
                device_memory.physical().copy_out(paddr, &mut slot.bytes[..bytes]);
            } else {
                device_memory.read_block_unsafe(device_addr, &mut slot.bytes[..bytes]);
            }
        }
        slot.device_addr = device_addr;
        slot.size = size;
        slot.bound_size = bound_size;
        let span = runtime.bind_mapped_uniform_buffer(stage, binding_index, bound_size);
        if snapshot {
            span[..bytes].copy_from_slice(&slot.bytes[..bytes]);
        } else if let Some(paddr) = direct_paddr {
            device_memory.physical().copy_out(paddr, &mut span[..bytes]);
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

    if let Some(paddr) = direct_paddr {
        let same_bytes = slot_size_compatible(slot, size, bound_size)
            && device_memory.physical().matches(paddr, &slot.bytes[..bytes]);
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
        let enter_direct = !same_bytes && !verify_keeps && slot.misses + 1 >= MISS_STREAK;
        if same_bytes {
            span[..bytes].copy_from_slice(&slot.bytes[..bytes]);
        } else if !enter_direct {
            device_memory.physical().copy_out(paddr, &mut slot.bytes[..bytes]);
            span[..bytes].copy_from_slice(&slot.bytes[..bytes]);
        } else {
            device_memory.physical().copy_out(paddr, &mut span[..bytes]);
        }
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

/// EDEN_NX2_UBO_KEEP_VERIFY: whether guest memory still holds the bytes the slot's last bind read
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
    device_memory.read_block_unsafe(device_addr, &mut reuse.scratch[..bytes]);
    slot.bytes[..bytes] == reuse.scratch[..bytes]
}
