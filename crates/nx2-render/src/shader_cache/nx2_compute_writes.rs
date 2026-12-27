//! `video_core/nx2_compute_writes.h` (upstream reference): which storage buffers a compute program writes, for the compute engine
//! (`engines/kepler_compute.cpp:2748`), which places a dispatch by them before its pipeline is looked up.
//!
//! C++ writes a slot under a sequence number, as the split's threads share the table. A lock for each set does it here.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use nx2_gpu::list_slots::is_placeholder;
use nx2_gpu::memory_manager::MemoryManager;
use nx2_gpu::native_qmd::Descriptor;

use crate::cache_types::{DAddr, GPUVAddr};
use crate::shader_environment::shader_info::{
    Info, StorageWriteExtent, resolve_storage_write_extent,
};

pub const MAX_WRITTEN_SSBOS: usize = 16;
pub const MAX_NULL_POINTER_SLOTS: usize = 8;
pub const TABLE_SETS: usize = 2048;
pub const TABLE_WAYS: usize = 8;

#[derive(Clone, Copy, Debug)]
pub struct WrittenSsboSlot {
    pub cbuf_index: u8,
    pub cbuf_offset: u16,
    pub indirect_offset: u32,
    pub write_extent: StorageWriteExtent,
}

impl Default for WrittenSsboSlot {
    fn default() -> Self {
        Self {
            cbuf_index: 0,
            cbuf_offset: 0,
            indirect_offset: !0,
            write_extent: StorageWriteExtent::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NullPointerSlot {
    pub cbuf_index: u8,
    pub cbuf_offset: u16,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Schema {
    pub address_space: u64,
    pub code_addr: u64,
    pub generation: u64,
    pub placeable: bool,
    pub count: u8,
    pub null_count: u8,
    pub slots: [WrittenSsboSlot; MAX_WRITTEN_SSBOS],
    pub null_slots: [NullPointerSlot; MAX_NULL_POINTER_SLOTS],
}

pub fn invalidate_all() {
    GENERATION.fetch_add(1, Ordering::Release);
}

type Set = [Schema; TABLE_WAYS];
static GENERATION: AtomicU64 = AtomicU64::new(1);
static TABLE: LazyLock<Vec<Mutex<Set>>> =
    LazyLock::new(|| (0..TABLE_SETS).map(|_| Mutex::new(Set::default())).collect());

#[must_use]
pub fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

const fn set_index(address_space: u64, code_addr: u64) -> usize {
    let hash = (code_addr ^ address_space.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (hash >> 32) as usize & (TABLE_SETS - 1)
}

pub fn publish(address_space: u64, code_addr: u64, info: &Info, null_pointer_slots: &[(u32, u32)]) {
    let mut schema =
        Schema { address_space, code_addr, generation: generation(), ..Schema::default() };
    let mut ok = true;
    if info.stores_global_memory
        || info.image_buffer_descriptors.iter().any(|desc| desc.is_written)
        || null_pointer_slots.len() > MAX_NULL_POINTER_SLOTS
    {
        ok = false;
    }
    if ok {
        for (cbuf_index, cbuf_offset) in null_pointer_slots {
            if *cbuf_index >= 8 || *cbuf_offset > 0xffff {
                ok = false;
                break;
            }
            schema.null_slots[usize::from(schema.null_count)] =
                NullPointerSlot { cbuf_index: *cbuf_index as u8, cbuf_offset: *cbuf_offset as u16 };
            schema.null_count += 1;
        }
    }
    if ok {
        for desc in info.storage_buffers_descriptors.iter().filter(|desc| desc.is_written) {
            if desc.count != 1
                || desc.cbuf_index >= 8
                || usize::from(schema.count) >= MAX_WRITTEN_SSBOS
            {
                ok = false;
                break;
            }
            schema.slots[usize::from(schema.count)] = WrittenSsboSlot {
                cbuf_index: desc.cbuf_index as u8,
                cbuf_offset: desc.cbuf_offset as u16,
                indirect_offset: desc.indirect_offset,
                write_extent: desc.write_extent,
            };
            schema.count += 1;
        }
    }
    schema.placeable = ok;

    let mut set = TABLE[set_index(address_space, code_addr)].lock().expect("a set");
    let target = set
        .iter()
        .position(|current| {
            current.generation != schema.generation
                || (current.address_space == address_space && current.code_addr == code_addr)
        })
        .unwrap_or(0);
    set[target] = schema;
}

#[must_use]
pub fn lookup(address_space: u64, code_addr: u64) -> Option<Schema> {
    let generation = generation();
    let set = TABLE[set_index(address_space, code_addr)].lock().expect("a set");
    let found = set.iter().find(|schema| {
        schema.generation == generation
            && schema.address_space == address_space
            && schema.code_addr == code_addr
    });
    found.copied()
}

/// Where the constant buffer `index` of a launch is. `None` when its address has more bits than there are.
const fn const_buffer(qmd: &Descriptor, index: u8) -> Option<GPUVAddr> {
    let high = qmd[33 + index as usize * 2];
    if high & 0x1_ff00 != 0 {
        return None;
    }
    Some((high as GPUVAddr & 0xff) << 32 | qmd[32 + index as usize * 2] as GPUVAddr)
}

/// `PlaceNativeQmdWrites` (kepler_compute.cpp:2743): the ranges of the storage buffers that a launch writes, for the front of
/// the split graphics thread. `None` when its program was not looked up yet, writes elsewhere, too, or a pointer cannot be read.
pub fn place(
    memory: MemoryManager<'_>,
    space: u32,
    qmd: &Descriptor,
    read: &dyn Fn(GPUVAddr, &mut [u8]) -> bool,
) -> Option<Vec<(DAddr, u64)>> {
    let is_listed = qmd[12..15].iter().any(|&word| is_placeholder(word));
    let block = [qmd[18] >> 16, qmd[19] & 0xffff, qmd[19] >> 16];
    let grid = [qmd[12], qmd[13] & 0xffff, qmd[14] & 0xffff];
    if block[0] == 0
        || block[1] == 0
        || block[2] == 0
        || (!is_listed && (grid[0] == 0 || grid[1] == 0 || grid[2] == 0))
    {
        return Some(Vec::new());
    }
    let program = GPUVAddr::from(qmd[49] & 0x1_ffff) << 32 | GPUVAddr::from(qmd[48]);
    let schema = lookup(space.into(), program)?;
    if !schema.placeable {
        return None;
    }
    let pointer = |at: GPUVAddr| {
        let mut bytes = [0; 8];
        read(at, &mut bytes).then(|| u64::from_le_bytes(bytes))
    };
    let is_bound = |index: u8| qmd[20] >> index & 1 != 0;
    for slot in &schema.null_slots[..schema.null_count.into()] {
        if is_bound(slot.cbuf_index) {
            let base = const_buffer(qmd, slot.cbuf_index)?;
            let val = pointer(base + GPUVAddr::from(slot.cbuf_offset))?;
            if val != 0 {
                return None;
            }
        }
    }
    let mut places = Vec::new();
    for slot in &schema.slots[..schema.count.into()] {
        if !is_bound(slot.cbuf_index) {
            continue;
        }
        let cb_base = const_buffer(qmd, slot.cbuf_index)?;
        let mut at = cb_base + GPUVAddr::from(slot.cbuf_offset);
        if slot.indirect_offset != !0 {
            let holder = pointer(at)?;
            if holder == 0 {
                continue;
            }
            at = holder + GPUVAddr::from(slot.indirect_offset);
        }
        let (Some(buffer), Some(next)) = (pointer(at), pointer(at + 8)) else {
            return None;
        };
        let aligned = buffer & !0xff;
        let Some(device) = memory.gpu_to_cpu_address(aligned).filter(|_| buffer != 0) else {
            continue;
        };
        // As the buffer cache binds it.
        let layout_cap =
            if next != 0 && next <= u64::from(u32::MAX) { next.max(8 << 20) } else { 8 << 20 };
        let layout_size = (memory.get_memory_layout_size_capped(aligned, layout_cap as usize)
            as u64)
            .min(u32::MAX.into());
        let bare = layout_size.min(8 << 20);
        let is_size = next != 0 && next <= layout_size;
        let size = match is_size && next > bare {
            true => next.min((1 << 30) - (64 << 10)),
            false => bare,
        };
        let size = memory.max_continuous_range(aligned, size as usize) as u64;
        let grid = (!is_listed).then_some(&grid);
        let extent = grid
            .and_then(|grid| resolve_storage_write_extent(&slot.write_extent, &block, Some(grid)));
        let written = extent.map_or(size, |extent| size.min((buffer - aligned) + extent));
        if written != 0 {
            places.push((device, written));
        }
    }
    Some(places)
}
