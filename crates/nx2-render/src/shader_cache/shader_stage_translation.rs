//! `video_core/shader_stage_translation` (.h and.cpp) (upstream reference).
//!
//! `ShaderPools` is not here: nx2-shader keeps what it makes itself, so nobody lends it memory.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::shader_jobs::{ShaderJobScheduler, parallel_for};
use crate::shader_environment::shader_info::HostTranslateInfo;
use crate::shader_environment::translate::{Program, translate_program};
use crate::shader_environment::{Environment, ShaderError, ShaderResult};

/// One graphics stage of a pipeline translated on a CPU worker of the shader jobs, so the stages
/// of a pipeline translate at once (shader cache v2). Each stage has its own environment, as an
/// environment memoizes what it reads.
pub struct StageTranslation<'a> {
    pub env: &'a mut (dyn Environment + Send),

    /// `program` and `exception`
    pub program: Option<ShaderResult<Program>>,
    /// Time the translation took on its thread
    pub time: Duration,
}

impl<'a> StageTranslation<'a> {
    pub fn new(env: &'a mut (dyn Environment + Send)) -> Self {
        Self { env, program: None, time: Duration::ZERO }
    }

    /// The translated program, or what the translation failed with
    pub fn take(&mut self) -> ShaderResult<Program> {
        self.program.take().unwrap_or_else(|| {
            Err(ShaderError::Runtime("Stage translation cancelled by a shutdown".to_owned()))
        })
    }
}

/// Bytes of one texture descriptor (Tegra::Texture::TICEntry)
pub const TEXTURE_DESCRIPTOR_BYTES: u64 = 32;

/// The largest texture descriptor pool the GPU thread flushes before a pipeline's stages
/// translate on workers; past it they translate on the GPU thread. The flush copies nothing: the
/// caches write back what the host GPU wrote over the range, one call per mapped big page (64 or
/// 128 KiB), so a pool this size costs at most 64 calls per miss.
pub const MAX_FLUSHED_TEXTURE_POOL_BYTES: u64 = 4 << 20;

/// Bytes of a texture descriptor pool whose last index is `tic_limit`
#[must_use]
pub const fn texture_pool_bytes(tic_limit: u32) -> u64 {
    (tic_limit as u64 + 1) * TEXTURE_DESCRIPTOR_BYTES
}

/// True when the pool of `tic_limit` is small enough to flush for a translation on workers
#[must_use]
pub const fn can_flush_texture_pool(tic_limit: u32) -> bool {
    texture_pool_bytes(tic_limit) <= MAX_FLUSHED_TEXTURE_POOL_BYTES
}

/// Address of the last byte of the pool at `pool_addr` whose last index is `tic_limit`, or none
/// when it wraps past 2^64. The pool flushes whole only when this is inside the GPU address
/// space: MemoryManager::flush_region does nothing for a range that runs past its end.
#[must_use]
pub const fn texture_pool_last_address(pool_addr: u64, tic_limit: u32) -> Option<u64> {
    pool_addr.checked_add(texture_pool_bytes(tic_limit) - 1)
}

/// Translates every stage as a NeedNow job of `jobs`, the calling thread running those no worker
/// took, and returns once all are done. The environments must not be used elsewhere meanwhile.
pub fn translate_stages(
    jobs: &ShaderJobScheduler,
    stages: &mut [StageTranslation<'_>],
    host_info: &HostTranslateInfo,
) {
    // A lock for each stage, as the workers share the list. Each is taken once.
    let stages: Vec<_> = stages.iter_mut().map(Mutex::new).collect();
    parallel_for(jobs, stages.len(), &|index| {
        let mut stage = stages[index].lock().expect("one worker for a stage");
        let begin = Instant::now();
        stage.program = Some(translate_program(&mut *stage.env, host_info));
        stage.time = begin.elapsed();
    });
}
