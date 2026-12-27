//! `video_core/buffer_cache/indirect_buffer` (.h) (upstream reference).
//!
//! SPDX-License-Identifier: GPL-3.0-or-later

use super::buffer_cache_base::{
    BufferCache, BufferId, ObtainBufferOperation, ObtainBufferSynchronize,
};
use crate::cache_types::GPUVAddr;
use crate::memory_manager::MemoryManager;
use crate::renderer_vulkan::vk_buffer_cache::Runtime;

/// Dispatch arguments are three GPU-readable words. DiscardWrite would remove the producer's
/// pending downloads, allowing a later CPU-dirty page upload to replace them with stale bytes.
/// `mark_usage` also prevents a later upload from being reordered ahead of this read.
pub fn obtain_indirect_buffer(
    cache: &mut BufferCache,
    runtime: &mut Runtime<'_>,
    gpu_memory: &MemoryManager,
    address: GPUVAddr,
) -> (BufferId, u32) {
    let result = cache.obtain_buffer(
        runtime,
        gpu_memory,
        address,
        12,
        ObtainBufferSynchronize::FullSynchronize,
        ObtainBufferOperation::DoNothing,
    );
    cache.slot_buffers[result.0].mark_usage(runtime, u64::from(result.1), 12);
    result
}
