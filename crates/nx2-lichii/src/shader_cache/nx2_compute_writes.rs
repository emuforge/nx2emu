//! `video_core/nx2_compute_writes.h` of Lichii: which storage buffers a compute program writes, for the compute engine
//! (`engines/kepler_compute.cpp:2748`), which places a dispatch by them before its pipeline is looked up.
//!
//! C++ writes a slot under a sequence number, as the split's threads share the table. A lock for each set does it here.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use crate::shader_environment::shader_info::{Info, StorageWriteExtent};

pub const MAX_WRITTEN_SSBOS: usize = 16;
pub const MAX_NULL_POINTER_SLOTS: usize = 8;
pub const TABLE_SETS: usize = 2048;
pub const TABLE_WAYS: usize = 2;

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

type Set = [Schema; TABLE_WAYS];
static GENERATION: AtomicU64 = AtomicU64::new(1);
static TABLE: LazyLock<Vec<Mutex<Set>>> =
    LazyLock::new(|| (0..TABLE_SETS).map(|_| Mutex::new(Set::default())).collect());

#[must_use]
pub fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

pub fn invalidate_all() {
    GENERATION.fetch_add(1, Ordering::Release);
}

const fn set_index(address_space: u64, code_addr: u64) -> usize {
    let hash = (code_addr ^ address_space.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (hash >> 32) as usize & (TABLE_SETS - 1)
}

pub fn publish(
    address_space: u64,
    code_addr: u64,
    info: &Info,
    null_pointer_slots: &[(u32, u32)],
) {
    let mut schema =
        Schema { address_space, code_addr, generation: generation(), ..Schema::default() };
    let mut ok = null_pointer_slots.len() <= MAX_NULL_POINTER_SLOTS
        && !info.stores_global_memory
        && !info.image_buffer_descriptors.iter().any(|desc| desc.is_written);
    if ok {
        for (cbuf_index, cbuf_offset) in null_pointer_slots {
            if *cbuf_index >= 8 || *cbuf_offset > 0xffff {
                ok = false;
                break;
            }
            schema.null_slots[usize::from(schema.null_count)] = NullPointerSlot {
                cbuf_index: *cbuf_index as u8,
                cbuf_offset: *cbuf_offset as u16,
            };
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
