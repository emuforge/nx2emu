//! `video_core/buffer_cache/uniform_stream_reuse` (.h) of Lichii.
//!
//! `DirectUniformPointer` is `get_span` here: a place in guest memory, which is compared and copied
//! there. The page kept per slot is out, as looking up a place takes no longer.
//! The state of all caches lies in the buffer cache, not in a static.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::OnceLock;

use super::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::renderer_vulkan::vk_buffer_cache::{Runtime, StreamUniformRef};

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
    /// 0: nothing streamed yet
    pub size: u32,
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
            size: 0,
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
            slot.tick = 0;
            slot.misses = 0;
            slot.direct = 0;
            slot.direct_cap = DIRECT_BINDS;
        }
    }
}

const fn qualifies(stage: usize, index: u32, size: u32) -> bool {
    size != 0 && size <= MAX_BYTES && stage < NUM_STAGES && (index as usize) < NUM_SLOTS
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
/// same. Returns false (nothing bound) when the buffer does not qualify, so the caller binds it the
/// classic way.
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
    verify_keeps: bool,
    kept_size: Option<&mut u32>,
) -> bool {
    if !qualifies(stage, index, size) {
        return false;
    }
    if let Some(kept_size) = kept_size {
        *kept_size = size;
    }
    let slot = &mut reuse.slots[stage][index as usize];
    let bytes = size as usize;
    if slot.direct != 0 {
        // Keeps use the allocation, not its CPU copy. The next comparison and the verifier still
        // need the previous bind's bytes. Never read back from the mapped memory.
        slot.direct -= 1;
        let snapshot = slot.direct == 0 || verify_keeps;
        if snapshot {
            device_memory.read_block_unsafe(device_addr, &mut slot.bytes[..bytes]);
        }
        slot.device_addr = device_addr;
        slot.size = size;
        let span = runtime.bind_mapped_uniform_buffer(stage, binding_index, size);
        if snapshot {
            span.copy_from_slice(&slot.bytes[..bytes]);
        } else {
            device_memory.read_block_unsafe(device_addr, span);
        }
        slot.ref_ = runtime.last_stream_uniform_ref();
        slot.tick = runtime.current_tick();
        return true;
    }

    let place = device_memory.get_span(device_addr, u64::from(size));
    let memory = device_memory.physical();
    let scratch = &mut reuse.scratch[..bytes];
    if place.is_none() {
        device_memory.read_block_unsafe(device_addr, scratch);
    }

    let same_bytes = slot.size >= size
        && match place {
            Some(place) => memory.is_same(place, &slot.bytes[..bytes]),
            None => slot.bytes[..bytes] == *scratch,
        };
    if same_bytes && stream_uniform_slot_alive(runtime, &slot.ref_, slot.tick) {
        slot.misses = 0;
        slot.direct_cap = DIRECT_BINDS;
        if slot.device_addr != device_addr {
            slot.device_addr = device_addr;
            slot.size = size;
        }
        runtime.rebind_stream_uniform(&slot.ref_, size);
        return true;
    }
    let copy = |to: &mut [u8]| match place {
        Some(place) => memory.copy_out(place, to),
        None => to.copy_from_slice(scratch),
    };
    copy(runtime.bind_mapped_uniform_buffer(stage, binding_index, size));
    slot.ref_ = runtime.last_stream_uniform_ref();
    // After the allocation: the tick the stream region is tagged with is the one current now.
    slot.tick = runtime.current_tick();
    slot.device_addr = device_addr;
    slot.size = size;
    if same_bytes {
        slot.misses = 0;
        slot.direct_cap = DIRECT_BINDS;
    } else {
        let enter_direct = !verify_keeps && slot.misses + 1 >= MISS_STREAK;
        if !enter_direct {
            copy(&mut slot.bytes[..bytes]);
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
) -> bool {
    if !qualifies(stage, index, size) {
        return false;
    }
    let slot = &reuse.slots[stage][index as usize];
    slot.size >= size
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
) -> bool {
    if !kept_uniform_matches(reuse, runtime, stage, index, device_addr, size) {
        return false;
    }
    runtime.rebind_stream_uniform(&reuse.slots[stage][index as usize].ref_, size);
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
) -> bool {
    if !qualifies(stage, index, size) {
        return false;
    }
    let slot = &reuse.slots[stage][index as usize];
    if slot.size < size || slot.device_addr != device_addr {
        return false;
    }
    let bytes = size as usize;
    device_memory.read_block_unsafe(device_addr, &mut reuse.scratch[..bytes]);
    slot.bytes[..bytes] == reuse.scratch[..bytes]
}
