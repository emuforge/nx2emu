//! `video_core/stage_cache` (.h and.cpp) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::Instant;

use crate::common::settings;
use crate::shader_environment::cityhash::city_hash64;
use crate::shader_environment::log::{log_error, log_info};
use crate::shader_environment::shader_info::{
    Bindings, ReplaceConstant, RuntimeInfo, Stage, TexturePixelFormat, TextureType,
};
use crate::shader_environment::translate::Program;
use crate::shader_environment::{Environment, EnvironmentBase, ShaderResult};

/// `ReadKind`
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReadKind {
    CbufValue,
    StoragePointer,
    IndirectStoragePointer,
    TextureType,
    TexturePixelFormat,
    TextureInteger,
    ViewportTransform,
    Replacement,
}

// Past this, the cache starts over (translations hold program metadata, emitted stages SPIR-V).
const MAX_BYTES: usize = 256 << 20;

/// A stage's SPIR-V for one runtime info, incoming bindings, and layout mode
#[derive(Clone, Debug, Default)]
pub struct Emitted {
    pub runtime_info: RuntimeInfo,
    pub bindings_in: Bindings,
    pub spirv: Vec<u32>,
    /// After emission, without IR
    pub program: Program,
    pub bindings_out: Bindings,
    pub separate_stage_bindings: bool,
}

impl Emitted {
    fn bytes(&self) -> usize {
        size_of::<Self>() + self.spirv.len() * size_of::<u32>()
    }

    fn matches(
        &self,
        runtime_info: &RuntimeInfo,
        bindings_in: &Bindings,
        separate_stage_bindings: bool,
    ) -> bool {
        self.separate_stage_bindings == separate_stage_bindings
            && self.bindings_in == *bindings_in
            && self.runtime_info == *runtime_info
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Read {
    kind: ReadKind,
    a: u32,
    b: u32,
    c: u32,
    value: u64,
}

#[derive(Debug, Default)]
pub struct Translation {
    pub signature: Vec<u8>,
    pub reads: Vec<Read>,
    /// After translation, without IR
    pub program: Program,
    /// Guarded by the cache's mutex in C++; its own here
    pub emitted: Mutex<Vec<Arc<Emitted>>>,
}

impl Translation {
    fn emitted(&self) -> MutexGuard<'_, Vec<Arc<Emitted>>> {
        self.emitted.lock().expect("the emitted stages")
    }
}

/// Reuses the translated and emitted native shader stages of a pipeline for another pipeline.
///
/// Pipelines that differ only in fixed state (blending, depth, render targets) or share a stage
/// (such as a heavy fragment shader paired with many vertex shaders) otherwise translate the same
/// programs again. A stage's IR depends only on its program, the environment's constant
/// properties, the recompiler settings and the answers to the reads translation makes; its SPIR-V
/// also on the runtime info, the bindings the earlier stages took, and whether stages use separate
/// descriptor sets (graphics pipeline libraries).
///
/// Thread safe: pipelines are built on the GPU thread, shader job workers and boot workers.
#[derive(Default)]
pub struct StageCache {
    store: Mutex<Store>,

    reused_pipelines: AtomicU64,
    reused_stages: AtomicU64,
    recorded_translations: AtomicU64,
    recorded_spirv: AtomicU64,
    verify_mismatches: AtomicU64,
    last_log: AtomicI64,
}

#[derive(Default)]
struct Store {
    translations: HashMap<u64, Vec<Arc<Translation>>>,
    bytes: usize,
}

/// Records the reads translation makes through it, forwarding everything to `inner`.
pub struct Recorder<'a> {
    inner: &'a mut (dyn Environment + Send),
    reads: Vec<Read>,
    logged: HashSet<(ReadKind, u32, u32, u32)>,
}

impl<'a> Recorder<'a> {
    pub fn new(inner: &'a mut (dyn Environment + Send)) -> Self {
        Self { inner, reads: Vec::new(), logged: HashSet::new() }
    }

    pub fn take_reads(&mut self) -> Vec<Read> {
        std::mem::take(&mut self.reads)
    }

    fn log(&mut self, kind: ReadKind, a: u32, b: u32, c: u32, value: u64) {
        // Only first reads: within one translation a repeated read gives the same answer.
        if self.logged.insert((kind, a, b, c)) {
            self.reads.push(Read { kind, a, b, c, value });
        }
    }
}

impl Environment for Recorder<'_> {
    fn code(&self) -> &[u64] {
        self.inner.code()
    }
    fn base(&self) -> &EnvironmentBase {
        self.inner.base()
    }
    fn read_instruction(&mut self, address: u32) -> ShaderResult<u64> {
        self.inner.read_instruction(address)
    }
    fn translate_program_address(&self, address: u32) -> ShaderResult<u32> {
        self.inner.translate_program_address(address)
    }
    fn is_native_program(&self) -> bool {
        self.inner.is_native_program()
    }
    fn is_cbuf_storage_buffer_pointer(&mut self, index: u32, offset: u32) -> ShaderResult<bool> {
        let value = self.inner.is_cbuf_storage_buffer_pointer(index, offset)?;
        self.log(ReadKind::StoragePointer, index, offset, 0, value.into());
        Ok(value)
    }
    fn is_cbuf_indirect_storage_buffer_pointer(
        &mut self,
        index: u32,
        offset: u32,
        indirect: u32,
    ) -> ShaderResult<bool> {
        let value = self.inner.is_cbuf_indirect_storage_buffer_pointer(index, offset, indirect)?;
        self.log(ReadKind::IndirectStoragePointer, index, offset, indirect, value.into());
        Ok(value)
    }
    fn null_storage_pointer_slots(&self) -> Vec<(u32, u32)> {
        self.inner.null_storage_pointer_slots()
    }
    fn mapped_storage_pointer_keys(&self) -> Vec<u64> {
        self.inner.mapped_storage_pointer_keys()
    }
    fn read_cbuf_value(&mut self, index: u32, offset: u32) -> ShaderResult<u32> {
        let value = self.inner.read_cbuf_value(index, offset)?;
        self.log(ReadKind::CbufValue, index, offset, 0, value.into());
        Ok(value)
    }
    fn read_texture_type(&mut self, handle: u32) -> ShaderResult<TextureType> {
        let value = self.inner.read_texture_type(handle)?;
        self.log(ReadKind::TextureType, handle, 0, 0, value as u64);
        Ok(value)
    }
    fn read_texture_pixel_format(&mut self, handle: u32) -> ShaderResult<TexturePixelFormat> {
        let value = self.inner.read_texture_pixel_format(handle)?;
        self.log(ReadKind::TexturePixelFormat, handle, 0, 0, value.0.into());
        Ok(value)
    }
    fn is_texture_pixel_format_integer(&mut self, handle: u32) -> ShaderResult<bool> {
        let value = self.inner.is_texture_pixel_format_integer(handle)?;
        self.log(ReadKind::TextureInteger, handle, 0, 0, value.into());
        Ok(value)
    }
    fn read_viewport_transform_state(&mut self) -> u32 {
        let value = self.inner.read_viewport_transform_state();
        self.log(ReadKind::ViewportTransform, 0, 0, 0, value.into());
        value
    }
    fn texture_bound_buffer(&self) -> u32 {
        self.inner.texture_bound_buffer()
    }
    fn texture_bound_buffer_is_register(&self) -> Option<bool> {
        self.inner.texture_bound_buffer_is_register()
    }
    fn local_memory_size(&self) -> u32 {
        self.inner.local_memory_size()
    }
    fn local_memory_high_size(&mut self) -> ShaderResult<u32> {
        self.inner.local_memory_high_size()
    }
    fn shared_memory_size(&self) -> u32 {
        self.inner.shared_memory_size()
    }
    fn workgroup_size(&self) -> [u32; 3] {
        self.inner.workgroup_size()
    }
    fn has_hle_macro_state(&self) -> bool {
        self.inner.has_hle_macro_state()
    }
    fn has_native_instructions(&self) -> bool {
        self.inner.has_native_instructions()
    }
    fn get_replace_const_buffer(&mut self, bank: u32, offset: u32) -> Option<ReplaceConstant> {
        let value = self.inner.get_replace_const_buffer(bank, offset);
        self.log(ReadKind::Replacement, bank, offset, 0, encode_replacement(value));
        value
    }
}

fn encode_replacement(value: Option<ReplaceConstant>) -> u64 {
    value.map_or(0, |value| 1 << 32 | value as u64)
}

const fn encode_optional_bool(value: Option<bool>) -> u8 {
    match value {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    }
}

impl StageCache {
    fn store(&self) -> MutexGuard<'_, Store> {
        self.store.lock().expect("the stage cache")
    }

    /// The bytes translation depends on besides the reads: program, slot, environment constants and
    /// the settings the recompiler reads.
    pub fn signature(
        env: &mut dyn Environment,
        unique_hash: u64,
        slot: usize,
    ) -> ShaderResult<Vec<u8>> {
        let mut bytes = unique_hash.to_le_bytes().to_vec();
        let mut put =
            |words: &[u32]| words.iter().for_each(|word| bytes.extend(word.to_le_bytes()));
        put(&[
            slot as u32,
            env.shader_stage() as u32,
            env.start_address(),
            env.is_proprietary_driver().into(),
            env.is_native_program().into(),
            env.has_native_instructions().into(),
        ]);
        put(&env.sph().raw);
        put(env.gp_passthrough_mask());
        put(env.mesh_registers());
        put(&env.mesh_primitive_header().raw);
        put(&[
            env.texture_bound_buffer(),
            encode_optional_bool(env.texture_bound_buffer_is_register()).into(),
            env.local_memory_size(),
        ]);
        if env.shader_stage() == Stage::Compute {
            put(&[env.local_memory_high_size()?]);
        }
        put(&[env.shared_memory_size()]);
        put(&env.workgroup_size());
        put(&[env.has_hle_macro_state().into()]);
        // What the recompiler reads from the settings, which can change during a session.
        // `renderer_debug`, `disable_shader_loop_safety_checks` and `fix_bloom_effects` reach
        // nothing in nx2-shader.
        let resolution = &settings::values.resolution_info;
        put(&[
            resolution.up_scale,
            resolution.down_shift,
            resolution.up_factor.to_bits(),
            resolution.down_factor.to_bits(),
            resolution.active.into(),
        ]);
        Ok(bytes)
    }

    /// A translation of `signature` whose reads `env` answers the same way, or none.
    pub fn find(&self, signature: &[u8], env: &mut dyn Environment) -> Option<Arc<Translation>> {
        let candidates = self.store().translations.get(&city_hash64(signature))?.clone();
        candidates.into_iter().find(|candidate| {
            // In the order translation read them: up to the first difference, every read is one
            // translating here would make too. An error is a disk cache environment without this
            // read, or a detached environment lacking uncaptured state for this candidate's read
            // path: translating it would fail here too.
            candidate.signature == signature
                && candidate.reads.iter().all(|read| answer(env, read) == Ok(read.value))
        })
    }

    /// The SPIR-V of `translation` for this runtime info, incoming bindings and layout mode, or
    /// none.
    pub fn find_emitted(
        &self,
        translation: &Translation,
        runtime_info: &RuntimeInfo,
        bindings_in: &Bindings,
        separate_stage_bindings: bool,
    ) -> Option<Arc<Emitted>> {
        let emitted = translation.emitted();
        let found = emitted
            .iter()
            .find(|emitted| emitted.matches(runtime_info, bindings_in, separate_stage_bindings));
        found.cloned()
    }

    /// Makes `emitted` findable as SPIR-V of `translation`, adding the translation unless the
    /// cache holds it or an equal one.
    pub fn add(&self, translation: &Arc<Translation>, emitted: Arc<Emitted>) {
        {
            let mut guard = self.store();
            let store = &mut *guard;
            let candidates =
                store.translations.entry(city_hash64(&translation.signature)).or_default();
            let known = candidates.iter().find(|candidate| {
                Arc::ptr_eq(candidate, translation)
                    || (candidate.signature == translation.signature
                        && candidate.reads == translation.reads)
            });
            let target = match known {
                Some(target) => Arc::clone(target),
                None => {
                    // New, or added again after the cache started over
                    candidates.push(Arc::clone(translation));
                    store.bytes += size_of::<Translation>()
                        + translation.signature.len()
                        + size_of_val(&translation.reads[..]);
                    let existing = translation.emitted();
                    store.bytes += existing.iter().map(|emitted| emitted.bytes()).sum::<usize>();
                    self.recorded_translations.fetch_add(1, Ordering::Relaxed);
                    Arc::clone(translation)
                }
            };
            let mut list = target.emitted();
            if list.iter().any(|existing| {
                existing.matches(
                    &emitted.runtime_info,
                    &emitted.bindings_in,
                    emitted.separate_stage_bindings,
                )
            }) {
                return;
            }
            store.bytes += emitted.bytes();
            list.push(emitted);
            drop(list);
            self.recorded_spirv.fetch_add(1, Ordering::Relaxed);
            if store.bytes > MAX_BYTES {
                // Translations in use elsewhere stay alive through their shared pointers.
                store.translations.clear();
                store.bytes = 0;
            }
        }
        self.log();
    }

    /// Program metadata without its IR.
    #[must_use]
    pub fn summary(program: &Program) -> Program {
        Program {
            info: program.info.clone(),
            stage: program.stage,
            workgroup_size: program.workgroup_size,
            output_topology: program.output_topology,
            output_vertices: program.output_vertices,
            invocations: program.invocations,
            local_memory_size: program.local_memory_size,
            shared_memory_size: program.shared_memory_size,
            is_geometry_passthrough: program.is_geometry_passthrough,
            mesh: program.mesh.clone(),
            body: None,
        }
    }

    /// Whether two programs have the same metadata (what summary keeps).
    #[must_use]
    pub fn same_summary(a: &Program, b: &Program) -> bool {
        a.info == b.info
            && a.stage == b.stage
            && a.workgroup_size == b.workgroup_size
            && a.output_topology == b.output_topology
            && a.output_vertices == b.output_vertices
            && a.invocations == b.invocations
            && a.local_memory_size == b.local_memory_size
            && a.shared_memory_size == b.shared_memory_size
            && a.is_geometry_passthrough == b.is_geometry_passthrough
            && a.mesh == b.mesh
    }

    /// Counts for the periodic log line: a pipeline built from reused stages only, partial stage
    /// reuse, and verify mismatches.
    pub fn count_reused_pipeline(&self, stages: usize) {
        self.reused_pipelines.fetch_add(1, Ordering::Relaxed);
        self.reused_stages.fetch_add(stages as u64, Ordering::Relaxed);
        self.log();
    }

    pub fn count_reused_stages(&self, stages: usize) {
        self.reused_stages.fetch_add(stages as u64, Ordering::Relaxed);
        self.log();
    }

    pub fn count_verify_mismatch(&self, unique_hash: u64) {
        self.verify_mismatches.fetch_add(1, Ordering::Relaxed);
        log_error!("Stage cache: reused stage {unique_hash:016x} differs from a fresh build");
    }

    fn log(&self) {
        static START: LazyLock<Instant> = LazyLock::new(Instant::now);
        let now = START.elapsed().as_secs() as i64;
        let last = self.last_log.load(Ordering::Relaxed);
        if now - last < 10
            || self
                .last_log
                .compare_exchange(last, now, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
        {
            return;
        }
        log_info!(
            "Stage cache: {} pipelines built from reused stages ({} stages), {} translations and \
             {} SPIR-V recorded, {} verify mismatches",
            self.reused_pipelines.load(Ordering::Relaxed),
            self.reused_stages.load(Ordering::Relaxed),
            self.recorded_translations.load(Ordering::Relaxed),
            self.recorded_spirv.load(Ordering::Relaxed),
            self.verify_mismatches.load(Ordering::Relaxed)
        );
    }
}

fn answer(env: &mut dyn Environment, read: &Read) -> ShaderResult<u64> {
    Ok(match read.kind {
        ReadKind::CbufValue => env.read_cbuf_value(read.a, read.b)?.into(),
        ReadKind::StoragePointer => env.is_cbuf_storage_buffer_pointer(read.a, read.b)?.into(),
        ReadKind::IndirectStoragePointer => {
            env.is_cbuf_indirect_storage_buffer_pointer(read.a, read.b, read.c)?.into()
        }
        ReadKind::TextureType => env.read_texture_type(read.a)? as u64,
        ReadKind::TexturePixelFormat => env.read_texture_pixel_format(read.a)?.0.into(),
        ReadKind::TextureInteger => env.is_texture_pixel_format_integer(read.a)?.into(),
        ReadKind::ViewportTransform => env.read_viewport_transform_state().into(),
        ReadKind::Replacement => encode_replacement(env.get_replace_const_buffer(read.a, read.b)),
    })
}
