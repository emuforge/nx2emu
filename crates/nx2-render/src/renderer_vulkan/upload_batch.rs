//! `video_core/renderer_vulkan/upload_batch` (.h) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use ash::vk;

use crate::vulkan_common::vulkan_wrapper::{
    CommandBuffer, PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
};

/// Copies with the same source and destination, consecutive in `copies`.
#[derive(Clone, Copy, Debug)]
pub struct Group {
    pub src: vk::Buffer,
    pub dst: vk::Buffer,
    pub first: u32,
    pub count: u32,
}

/// Uploads in order (`Scheduler::record_upload`) waiting to be recorded as one command: their
/// copies run between one barrier before and one after. Copies of one batch may run in any
/// order and at once, so a batch never holds two copies that write the same bytes, or one that
/// writes a buffer another reads.
#[derive(Default)]
pub struct UploadBatch {
    pub copies: Vec<vk::BufferCopy>,
    pub groups: Vec<Group>,
}

impl UploadBatch {
    /// More copies than this go in a later batch. It bounds `can_add`'s checks on the recording
    /// thread, at the cost of two barriers per this many uploads.
    pub const MAX_COPIES: usize = 64;

    #[must_use]
    pub fn empty(&self) -> bool {
        self.copies.is_empty()
    }

    /// Whether these copies can join the batch: it has room, they read no buffer a copy in it
    /// writes and write none it reads, and they write no byte of dst that a copy in it writes.
    /// Otherwise the batch is recorded first.
    #[must_use]
    pub fn can_add(&self, src: vk::Buffer, dst: vk::Buffer, new_copies: &[vk::BufferCopy]) -> bool {
        if self.copies.len() + new_copies.len() > Self::MAX_COPIES {
            return false;
        }
        for group in &self.groups {
            if src == group.dst || dst == group.src {
                return false;
            }
            if group.dst != dst {
                continue;
            }
            for index in group.first..group.first + group.count {
                let pending = &self.copies[index as usize];
                for copy in new_copies {
                    if copy.dst_offset < pending.dst_offset + pending.size
                        && pending.dst_offset < copy.dst_offset + copy.size
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Records a batch: the barrier before an in-order buffer copy (`BufferCacheRuntime::copy_buffer`'s),
    /// the copies, and the barrier after one, made to reach transfers as well.
    /// Recorded one by one, the barriers between two uploads ordered the copies before them
    /// ahead of the copies after them, which `can_add` makes needless, and ahead of all later work:
    /// graphics and compute through the barrier after a copy, transfers (in later submissions
    /// too) through the barrier before the next one. The barrier after the batch does both.
    pub fn record(cmdbuf: CommandBuffer, batch_copies: &[vk::BufferCopy], batch_groups: &[Group]) {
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
        for group in batch_groups {
            let first = group.first as usize;
            cmdbuf.copy_buffer(
                group.src,
                group.dst,
                &batch_copies[first..first + group.count as usize],
            );
        }
        cmdbuf.pipeline_barrier_memory(
            vk::PipelineStageFlags::TRANSFER,
            PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
            vk::DependencyFlags::empty(),
            &write_barrier,
        );
    }

    pub fn add(&mut self, src: vk::Buffer, dst: vk::Buffer, new_copies: &[vk::BufferCopy]) {
        let first = self.copies.len() as u32;
        let count = new_copies.len() as u32;
        self.copies.extend_from_slice(new_copies);
        match self.groups.last_mut() {
            Some(last) if last.src == src && last.dst == dst => last.count += count,
            _ => self.groups.push(Group { src, dst, first, count }),
        }
    }
}
