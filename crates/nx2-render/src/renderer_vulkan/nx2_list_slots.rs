//! `video_core/renderer_vulkan/nx2_list_slots` (.h,.cpp) (upstream reference).
//!
//! `BufferArena::Collecting()` is false without the split, so the copies are recorded on the
//! scheduler, which plays what the arena queued first, and an owed word waits for a tick. The
//! statistics and checks of NX2EMU_LIST_INDIRECT_CHECK are not here.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;

use crate::buffer_cache::nx2_list_indirect::{
    SLOT_COUNT, SLOT_WORDS, is_placeholder, placeholder_slot, placeholder_word,
};
use crate::buffer_cache::nx2_owed_words::{OwedReader, OwedWords, Word};
use crate::cache_types::DAddr;
use crate::renderer_vulkan::vk_buffer_arena::{Barrier, BufferArena, CopyMode};
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::{
    Buffer, CommandBuffer, PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
};

pub const SLOT_BYTES: u32 = 32;
pub const DISPATCH_OFFSET: u32 = 16;

const NO_ENTRY: u32 = !0;
const SLOT_WORD_BYTES: u32 = SLOT_WORDS * 4;
const READBACK_SLOTS: usize = 256;

/// Slots for GPU-written command list words the host GPU takes over (Nx2ListIndirect). A slot is
/// SLOT_BYTES of device-local memory: the list's words as found at the list's place (the snapshot,
/// raw), and at DISPATCH_OFFSET the same three as a dispatch takes a grid: width, height & 0xffff,
/// depth & 0xffff (a VkDispatchIndirectCommand). Holds keep a slot from being used again: the
/// front's while its macros' words hold the slot's placeholders, the back's while a QMD's grid or a
/// word compute dispatches bind as constant buffer data holds them.
///
/// The words the front's inline uploads put placeholders in are owed words: while one holds its
/// placeholder in guest memory, a host GPU read of it from the buffer cache or a uniform stream
/// gets the slot word copied over it (`patch`, recorded after the read's bytes were filled in). The
/// slot word lands in guest memory once the host GPU ran the work before the upload (`land_done`),
/// or at once for a reader that flushes or a guest CPU read (`land_range`). No page is marked
/// GPU-modified for them, so uniform binds of their pages keep streaming guest memory.
pub struct Nx2ListSlots {
    buffer: Buffer,
    /// `read`'s, host-visible
    readback: Buffer,
    /// The owed slot words, host-visible: SLOT_WORD_BYTES a slot
    landing: Buffer,
    holds: Arc<ListSlotHolds>,
    owed: OwedWords,
    /// By QMD device address
    qmd_slots: HashMap<DAddr, [u32; 3]>,
    copies: Vec<vk::BufferCopy>,
    taken: Vec<Word>,
    patched_binds: u64,
}

impl Default for Nx2ListSlots {
    fn default() -> Self {
        Self {
            buffer: Buffer::default(),
            readback: Buffer::default(),
            landing: Buffer::default(),
            holds: Arc::default(),
            owed: OwedWords::default(),
            qmd_slots: HashMap::new(),
            copies: Vec::new(),
            taken: Vec::new(),
            patched_binds: 0,
        }
    }
}

/// How many hold each slot. The front of the split graphics thread takes slots while the back draws.
pub struct ListSlotHolds {
    counts: Vec<AtomicU32>,
    /// Where `acquire` looks first
    next: AtomicU32,
}

impl Default for ListSlotHolds {
    fn default() -> Self {
        Self {
            counts: (0..SLOT_COUNT).map(|_| AtomicU32::new(0)).collect(),
            next: AtomicU32::new(0),
        }
    }
}

impl ListSlotHolds {
    /// A slot nobody holds, held for the caller.
    #[must_use]
    pub fn acquire(&self) -> Option<u32> {
        let next = self.next.load(Ordering::Relaxed);
        let slot = (0..SLOT_COUNT).map(|i| next.wrapping_add(i) % SLOT_COUNT).find(|&slot| {
            let count = &self.counts[slot as usize];
            count.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok()
        })?;
        self.next.store(slot + 1, Ordering::Relaxed);
        Some(slot)
    }

    fn add(&self, slot: u32) {
        self.counts[slot as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Drops a hold of `slot`.
    pub fn release(&self, slot: u32) {
        let Some(count) = self.counts.get(slot as usize) else { return };
        let less = |count: u32| count.checked_sub(1);
        if count.try_update(Ordering::Release, Ordering::Relaxed, less).is_err() {
            eprintln!("Nx2 list slot {slot} released without a hold");
        }
    }

    #[must_use]
    pub fn held(&self, slot: u32) -> bool {
        self.counts.get(slot as usize).is_some_and(|count| count.load(Ordering::Acquire) != 0)
    }
}

const fn buffer_copy(src_offset: u64, dst_offset: u64, size: u64) -> vk::BufferCopy {
    vk::BufferCopy { src_offset, dst_offset, size }
}

fn create_download_buffer(memory_allocator: &MemoryAllocator, size: u64) -> Buffer {
    let ci = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    memory_allocator.create_buffer(&ci, MemoryUsage::Download).expect("vkCreateBuffer")
}

/// Records `regions` from `src` to `dst` outside a render pass, between barriers as
/// `BufferCacheRuntime::copy_buffer` puts them: after every write and read before (a slot a copy
/// writes may be read by an earlier dispatch or copy), before every read and write after.
pub fn record_copies(
    scheduler: &mut Scheduler,
    src: vk::Buffer,
    dst: vk::Buffer,
    regions: &[vk::BufferCopy],
) {
    Scheduler::count_copy(1);
    scheduler.request_outside_render_pass_operation_context();
    let list = regions.to_vec();
    scheduler.record(move |cmdbuf: CommandBuffer| {
        let read_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        let write_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        cmdbuf.pipeline_barrier_memory(
            PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &read_barrier,
        );
        cmdbuf.copy_buffer(src, dst, &list);
        cmdbuf.pipeline_barrier_memory(
            vk::PipelineStageFlags::TRANSFER,
            PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
            vk::DependencyFlags::empty(),
            &write_barrier,
        );
    });
}

/// Records a barrier that makes transfer writes visible to the host, after a fence wait.
fn record_host_barrier(scheduler: &mut Scheduler) {
    scheduler.record(|cmdbuf: CommandBuffer| {
        // A fence makes device writes available, not visible to the host.
        let host_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        cmdbuf.pipeline_barrier_memory(
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &host_barrier,
        );
    });
}

impl Nx2ListSlots {
    pub const SLOT_COUNT: u32 = SLOT_COUNT;
    pub const SLOT_BYTES: u32 = SLOT_BYTES;
    pub const DISPATCH_OFFSET: u32 = DISPATCH_OFFSET;

    /// Whether the slots' buffers exist: their first fill records on the scheduler.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.buffer.is_some() && self.landing.is_some()
    }

    #[must_use]
    pub fn holds(&self) -> Arc<ListSlotHolds> {
        self.holds.clone()
    }

    /// Drops a hold of `slot`.
    pub fn release(&mut self, slot: u32) {
        self.holds.release(slot);
    }

    #[must_use]
    pub fn held(&self, slot: u32) -> bool {
        self.holds.held(slot)
    }

    /// Records the copy of the `count` words at `src_offset` of `src` (the list's host buffer, the
    /// copy's use of the words marked) into `slot`. When `arena.is_collecting()` is true, records
    /// into the active `CommandArena` without touching `scheduler`.
    #[expect(clippy::too_many_arguments)]
    pub fn snapshot(
        &mut self,
        memory_allocator: &MemoryAllocator,
        arena: &mut BufferArena,
        mut scheduler: Option<&mut Scheduler>,
        src: vk::Buffer,
        src_offset: u64,
        count: u32,
        slot: u32,
        is_wide: bool,
    ) {
        if src == vk::Buffer::null() || slot >= SLOT_COUNT || count == 0 || count > SLOT_WORDS {
            return;
        }
        if !arena.is_collecting() {
            self.prepare(memory_allocator, scheduler.as_deref_mut().expect("scheduler"));
        } else if self.buffer.is_null() {
            return;
        }
        let base = u64::from(slot) * u64::from(SLOT_BYTES);
        let dispatch = base + u64::from(DISPATCH_OFFSET);
        self.copies.clear();
        self.copies.push(buffer_copy(src_offset, base, u64::from(count) * 4));
        if count == SLOT_WORDS {
            // The grid as a dispatch takes it: height and depth are 16 bits, and the width where
            // the device takes no more. The upper halves of their words in the slot stay 0 from
            // the fill (prepare).
            self.copies.push(buffer_copy(src_offset, dispatch, if is_wide { 4 } else { 2 }));
            self.copies.push(buffer_copy(src_offset + 4, dispatch + 4, 2));
            self.copies.push(buffer_copy(src_offset + 8, dispatch + 8, 2));
        }
        arena.outside_render_pass(scheduler.as_deref_mut(), None);
        arena.copy(scheduler, src, *self.buffer, &self.copies, CopyMode::Plain, true);
    }

    /// The word at `device_addr` was just written `value` (a placeholder) by an inline upload;
    /// `guest_word` is what guest memory holds there now. Whether it is owed now. When
    /// `arena.is_collecting()` is true, records into the active `CommandArena` without touching
    /// `scheduler`.
    pub fn note_owed(
        &mut self,
        memory_allocator: &MemoryAllocator,
        arena: &mut BufferArena,
        mut scheduler: Option<&mut Scheduler>,
        device_addr: DAddr,
        value: u32,
        guest_word: u32,
    ) -> bool {
        // The upload wrote over older owed words at these bytes.
        self.taken.clear();
        self.owed.take(device_addr, 4, &mut self.taken);
        self.release_taken();
        if guest_word != value || !is_placeholder(value) {
            return false; // It wrote nothing there
        }
        let slot = placeholder_slot(value);
        let word = placeholder_word(value);
        self.holds.add(slot);
        // The slot word's host copy, which land_taken reads once this stamp/tick ran. The slot stays
        // held while the word is owed, so no later snapshot changes it before then.
        if !arena.is_collecting() {
            self.prepare(memory_allocator, scheduler.as_deref_mut().expect("scheduler"));
            if self.landing.is_null() {
                self.landing = create_download_buffer(
                    memory_allocator,
                    u64::from(SLOT_COUNT) * u64::from(SLOT_WORD_BYTES),
                );
            }
        } else if !self.ready() {
            return false;
        }
        let word_offset = u64::from(word) * 4;
        let copy = buffer_copy(
            u64::from(slot) * u64::from(SLOT_BYTES) + word_offset,
            u64::from(slot) * u64::from(SLOT_WORD_BYTES) + word_offset,
            4,
        );
        arena.outside_render_pass(scheduler.as_deref_mut(), None);
        arena.copy(
            scheduler.as_deref_mut(),
            *self.buffer,
            *self.landing,
            &[copy],
            CopyMode::Plain,
            true,
        );
        arena.copy_barrier(scheduler, Barrier::HostRead);
        self.owed.note(device_addr, value, arena.now());
        true
    }

    fn release_taken(&mut self) {
        for word in std::mem::take(&mut self.taken) {
            self.release(placeholder_slot(word.value));
        }
    }

    /// An inline QMD with grid words x, y, z was just written at `device_addr`.
    pub fn note_inline_qmd_grid(&mut self, device_addr: DAddr, x: u32, y: u32, z: u32) {
        let mut slots = [NO_ENTRY; 3];
        let mut count = 0;
        for word in [x, y, z] {
            if !is_placeholder(word) {
                continue;
            }
            let slot = placeholder_slot(word);
            if !slots.contains(&slot) {
                slots[count] = slot;
                count += 1;
            }
        }
        if count == 0 && self.qmd_slots.is_empty() {
            return;
        }
        // The new holds first: an old hold of the same slot is dropped after them.
        for slot in &slots[..count] {
            self.holds.add(*slot);
        }
        let old = if count == 0 {
            self.qmd_slots.remove(&device_addr)
        } else {
            self.qmd_slots.insert(device_addr, slots)
        };
        for slot in old.into_iter().flatten() {
            if slot != NO_ENTRY {
                self.release(slot);
            }
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn has_owed(&self) -> bool {
        !self.owed.empty()
    }

    #[inline(always)]
    #[must_use]
    pub const fn owed_serial(&self) -> u64 {
        self.owed.serial()
    }

    /// Whether [device_addr, +size) holds an owed word.
    #[must_use]
    pub fn owes(&self, device_addr: DAddr, size: u64) -> bool {
        self.owed.overlaps(device_addr, size)
    }

    /// [first word, end of the last) of the owed words that overlap [device_addr, +size).
    #[must_use]
    pub fn owed_span(&self, device_addr: DAddr, size: u64) -> Option<(DAddr, DAddr)> {
        self.owed.span(device_addr, size)
    }

    /// A host GPU read by `reader` of [device_addr, +size), which `dst` holds at `offset`, filled
    /// already: records copies of the slot words owed there over it. `read` gives the word guest
    /// memory holds at a device address: a word that no longer holds its placeholder is no longer
    /// owed. Whether it copied any. `record(src, dst, copies)` records the copies.
    pub fn patch(
        &mut self,
        device_addr: DAddr,
        size: u32,
        dst: vk::Buffer,
        offset: u64,
        read: impl Fn(DAddr) -> u32,
        reader: OwedReader,
        record: impl FnOnce(vk::Buffer, vk::Buffer, &[vk::BufferCopy]),
    ) -> bool {
        if dst == vk::Buffer::null()
            || size == 0
            || !self.owed.overlaps(device_addr, u64::from(size))
        {
            return false;
        }
        self.copies.clear();
        self.taken.clear();
        let end = device_addr + u64::from(size);
        let copies = &mut self.copies;
        self.owed.for_each(
            device_addr,
            u64::from(size),
            |word| {
                if read(word.address) != word.value {
                    return false;
                }
                let first = word.address.max(device_addr);
                let last = (word.address + 4).min(end);
                if first < last {
                    let source = u64::from(placeholder_slot(word.value)) * u64::from(SLOT_BYTES)
                        + u64::from(placeholder_word(word.value)) * 4
                        + (first - word.address);
                    copies.push(buffer_copy(source, offset + (first - device_addr), last - first));
                }
                true
            },
            &mut self.taken,
        );
        self.release_taken();
        if self.copies.is_empty() {
            return false;
        }
        if reader == OwedReader::ComputeUniform {
            self.patched_binds += 1;
        }
        record(*self.buffer, dst, &self.copies);
        true
    }

    /// The host GPU wrote [device_addr, +size) (a shader, a copy or a clear), newer than the owed
    /// words there, which are owed no more.
    pub fn forget(&mut self, device_addr: DAddr, size: u64) {
        self.taken.clear();
        self.owed.take(device_addr, size, &mut self.taken);
        self.release_taken();
    }

    /// Between commands: lands the owed words whose snapshot the host GPU ran.
    /// `land(device_addr, placeholder, word)` writes the word over the placeholder in guest memory
    /// and tells the caches, unless something wrote it since (false).
    ///
    /// The C++ calls `land` here. It reaches back into the buffer cache, which these slots are a
    /// part of, so the words to land are returned and the caller lands them in order.
    #[must_use]
    pub fn land_done(&mut self, arena: &BufferArena) -> Vec<(DAddr, u32, u32)> {
        if self.owed.empty() {
            return Vec::new();
        }
        self.take_done(arena);
        self.land_taken()
    }

    /// Between commands: lands the owed words in [device_addr, +size) at once, for a reader that
    /// does not read through `patch` (waits for the host GPU). Returned as by `land_done`.
    #[must_use]
    pub fn land_range(
        &mut self,
        arena: &BufferArena,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        device_addr: DAddr,
        size: u64,
        _reader: OwedReader,
    ) -> Vec<(DAddr, u32, u32)> {
        self.taken.clear();
        self.owed.take(device_addr, size, &mut self.taken);
        if self.taken.is_empty() {
            return Vec::new();
        }
        self.wait_for_taken(arena, scheduler, state_tracker);
        self.land_taken()
    }

    /// The buffer and offset of `slot`'s VkDispatchIndirectCommand.
    #[must_use]
    pub fn dispatch_arguments(&self, slot: u32) -> (vk::Buffer, vk::DeviceSize) {
        (*self.buffer, u64::from(slot) * u64::from(SLOT_BYTES) + u64::from(DISPATCH_OFFSET))
    }

    /// The raw words of `slots`, three each, once the host GPU wrote them (submits and waits for
    /// it).
    pub fn read(
        &mut self,
        memory_allocator: &MemoryAllocator,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        slots: &[u32],
        words: &mut [u32],
    ) {
        words.fill(0);
        if self.buffer.is_null() {
            return;
        }
        if self.readback.is_null() {
            self.readback = create_download_buffer(
                memory_allocator,
                READBACK_SLOTS as u64 * u64::from(SLOT_WORD_BYTES),
            );
        }
        for (chunk, words) in
            slots.chunks(READBACK_SLOTS).zip(words.chunks_mut(READBACK_SLOTS * SLOT_WORDS as usize))
        {
            self.copies.clear();
            for (i, slot) in chunk.iter().enumerate() {
                self.copies.push(buffer_copy(
                    u64::from(*slot) * u64::from(SLOT_BYTES),
                    i as u64 * u64::from(SLOT_WORD_BYTES),
                    u64::from(SLOT_WORD_BYTES),
                ));
            }
            record_copies(scheduler, *self.buffer, *self.readback, &self.copies);
            record_host_barrier(scheduler);
            scheduler.finish(state_tracker);
            self.readback.invalidate();
            let count = chunk.len() * SLOT_WORDS as usize;
            for (word, bytes) in
                words.iter_mut().take(count).zip(self.readback.mapped().chunks_exact(4))
            {
                *word = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
        }
    }

    /// Dispatches whose constant buffers got owed words.
    #[must_use]
    pub fn patched_binds(&self) -> u64 {
        self.patched_binds
    }

    /// The slots' buffer, created on first use, zero-filled.
    fn prepare(&mut self, memory_allocator: &MemoryAllocator, scheduler: &mut Scheduler) {
        if self.buffer.is_some() {
            return;
        }
        let ci = vk::BufferCreateInfo::default()
            .size(u64::from(SLOT_COUNT) * u64::from(SLOT_BYTES))
            .usage(
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::INDIRECT_BUFFER,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        self.buffer =
            memory_allocator.create_buffer(&ci, MemoryUsage::DeviceLocal).expect("vkCreateBuffer");
        scheduler.request_outside_render_pass_operation_context();
        let dst = *self.buffer;
        scheduler.record(move |cmdbuf: CommandBuffer| {
            let write_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            cmdbuf.fill_buffer(dst, 0, vk::WHOLE_SIZE, 0);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::TRANSFER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::DependencyFlags::empty(),
                &write_barrier,
            );
        });
    }

    /// Takes the owed words whose arena stamp / tick the host GPU ran into `taken`.
    fn take_done(&mut self, arena: &BufferArena) {
        self.taken.clear();
        self.owed.take_done(|stamp| arena.is_free(stamp), &mut self.taken);
    }

    /// Waits for the host GPU to run the arena stamps / ticks of `taken`.
    fn wait_for_taken(
        &mut self,
        arena: &BufferArena,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
    ) {
        scheduler.join_recorders();
        let tick = self
            .taken
            .iter()
            .map(|word| arena.tick_of(word.tick).unwrap_or_else(|| scheduler.current_tick()))
            .max()
            .unwrap_or(0);
        scheduler.wait(state_tracker, tick);
    }

    /// The words of `taken`, whose ticks the host GPU ran, from the slot words' host copies
    /// (landing): the address, the placeholder and the word.
    fn land_taken(&mut self) -> Vec<(DAddr, u32, u32)> {
        if self.taken.is_empty() {
            return Vec::new();
        }
        self.landing.invalidate();
        let mut landed = Vec::with_capacity(self.taken.len());
        for word in std::mem::take(&mut self.taken) {
            let slot = placeholder_slot(word.value);
            let index = placeholder_word(word.value);
            let at = (slot * SLOT_WORD_BYTES + index * 4) as usize;
            let bytes: [u8; 4] = self.landing.mapped()[at..at + 4].try_into().expect("four bytes");
            landed.push((word.address, word.value, u32::from_ne_bytes(bytes)));
            // The word is read, so the slot may go before it is written to guest memory.
            self.release(slot);
        }
        landed
    }
}
