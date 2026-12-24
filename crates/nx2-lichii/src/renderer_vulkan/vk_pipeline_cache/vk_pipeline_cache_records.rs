//! `video_core/renderer_vulkan/vk_pipeline_cache_records` (.h and .cpp) of Lichii.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::renderer_vulkan::vk_graphics_pipeline::GraphicsPipelineCacheKey;
use crate::renderer_vulkan::vk_pipeline_cache::{
    ComputePipelineCacheKey, ComputePipelineLookupKey, record_lookup_key,
};
use crate::shader_cache::shader_cache_v2::cache_format::{RecordKind, tombstone_payload};
use crate::shader_cache::shader_cache_v2::cache_writer::CacheWriter;
use crate::shader_environment::log::log_warning;
use crate::shader_environment::{
    Environment, FileEnvironment, PipelineRecord, PipelineStream, check_compute_record,
    read_pipeline_payload,
};

/// <title>/vulkan_used.bin: the graphics pipelines recent sessions used, as key hash + sessions
/// since the last use.
pub const USED_PIPELINES_MAGIC: u32 = 0x3150_5545; // "EUP1"

/// `std::ios_base::failure`
pub(crate) fn failure(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// A pipeline key as the bytes that end a record
pub trait PipelineKey: Copy {
    const SIZE: usize;
    fn as_bytes(&self) -> &[u8];
    /// The first `SIZE` bytes
    fn from_bytes(bytes: &[u8]) -> Self;

    fn read(file: &mut dyn PipelineStream) -> io::Result<Self> {
        let mut bytes = vec![0; Self::SIZE];
        file.read_exact(&mut bytes)?;
        Ok(Self::from_bytes(&bytes))
    }
}

/// A plain structure of whole numbers without padding, read from and written as its bytes
macro_rules! pipeline_key {
    ($key:ty) => {
        impl $crate::renderer_vulkan::vk_pipeline_cache::vk_pipeline_cache_records::PipelineKey
            for $key
        {
            const SIZE: usize = size_of::<Self>();
            fn as_bytes(&self) -> &[u8] {
                // SAFETY: the structure is `repr(C)`, and no byte of it is padding.
                unsafe {
                    std::slice::from_raw_parts(std::ptr::from_ref(self).cast(), Self::SIZE)
                }
            }
            fn from_bytes(bytes: &[u8]) -> Self {
                assert!(bytes.len() >= Self::SIZE);
                // SAFETY: there are enough bytes, and any of them make up the structure's whole numbers.
                unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast()) }
            }
        }
    };
}
pub(crate) use pipeline_key;

/// Reads a used list, without the pipelines last used `max_age` or more sessions ago
#[must_use]
pub fn load_used_pipelines(path: &Path, max_age: u8) -> HashMap<u64, u8> {
    let mut used = HashMap::new();
    let Ok(file) = File::open(path) else {
        return used;
    };
    let mut file = BufReader::new(file);
    let mut word = [0; 4];
    if file.read_exact(&mut word).is_err()
        || u32::from_le_bytes(word) != USED_PIPELINES_MAGIC
        || file.read_exact(&mut word).is_err()
    {
        return used;
    }
    for _ in 0..u32::from_le_bytes(word) {
        let mut entry = [0; 9];
        if file.read_exact(&mut entry).is_err() {
            break;
        }
        let (hash, age) = entry.split_at(8);
        if age[0] < max_age {
            // lists saved with a longer window
            let hash = u64::from_le_bytes(hash.try_into().expect("eight bytes"));
            used.entry(hash).or_insert(age[0]);
        }
    }
    used
}

/// A compute translation read from the disk cache, and where it is in the file
pub struct CachedComputeTranslation {
    pub env: FileEnvironment,
    pub record: PipelineRecord,
}

pub fn read_cached_compute_translation(
    payload: &[u8],
    record: PipelineRecord,
    key: &ComputePipelineCacheKey,
) -> io::Result<CachedComputeTranslation> {
    let mut candidate = CachedComputeTranslation { env: FileEnvironment::default(), record };
    read_pipeline_payload(
        payload,
        &mut |file, env| {
            if ComputePipelineCacheKey::read(file)? != *key {
                return Err(failure("Compute pipeline record has another key"));
            }
            check_compute_record(&env, key.shared_memory_size, &key.workgroup_size)?;
            candidate.env = env;
            Ok(())
        },
        &mut |_, _| Err(failure("Graphics pipeline in a compute record")),
    )?;
    Ok(candidate)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachedComputeResult {
    Failed,
    ExactLayout,
    AnyLayout,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CachedComputeScope {
    AnyLayoutOnly,
    ExactLayoutOnly,
    EitherLayout,
}

pub type TranslateCachedCompute<'a> = &'a mut dyn FnMut(
    &ComputePipelineLookupKey,
    &mut FileEnvironment,
    CachedComputeScope,
) -> CachedComputeResult;

#[derive(Clone, Debug, Default)]
pub struct CachedComputeLoad {
    pub layouts: usize,
    pub incomplete: Vec<PipelineRecord>,
    pub copies: Vec<PipelineRecord>,
}

/// `std::ranges::includes` of sorted keys
fn includes(keys: &[u64], wanted: &[u64]) -> bool {
    let mut keys = keys.iter();
    wanted.iter().all(|wanted| keys.by_ref().find(|key| *key >= wanted) == Some(wanted))
}

/// Prefer candidates that keep the first record's pointers, then those that add the most.
fn order_compute_translations(candidates: &mut Vec<CachedComputeTranslation>) {
    if candidates.len() < 2 {
        return;
    }
    let keys: Vec<Vec<u64>> =
        candidates.iter().map(|candidate| candidate.env.mapped_storage_pointer_keys()).collect();
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by_key(|&index| {
        let keeps_first = includes(&keys[index], &keys[0]);
        // Those that don't keep the first record's pointers come last, in the order they have.
        (!keeps_first, if keeps_first { usize::MAX - keys[index].len() } else { 0 })
    });
    let mut taken: Vec<_> = std::mem::take(candidates).into_iter().map(Some).collect();
    candidates.extend(order.into_iter().filter_map(|index| taken[index].take()));
}

/// Warns once for each translation tried before `chosen` that asked for a value its record lacks
/// and that `add_unchosen_compute_translations` kept (neither in `incomplete` nor in `copies`, what
/// it added this time): kept, it fails the same way at each boot.
fn warn_kept_incomplete_translations(
    key: &ComputePipelineCacheKey,
    candidates: &[CachedComputeTranslation],
    chosen: usize,
    read_properties: u32,
    incomplete: &[PipelineRecord],
    copies: &[PipelineRecord],
) {
    let removed = |record: &PipelineRecord| {
        incomplete.iter().chain(copies).any(|other| other.begin == record.begin)
    };
    for candidate in candidates.iter().take(chosen) {
        if !candidate.env.asked_missing_value() || removed(&candidate.record) {
            continue;
        }
        let lookup = record_lookup_key(key, &candidate.env);
        log_warning!(
            "Compute pipeline record shader={:#016x} pipeline={:#016x} lacks a value this host's \
             translation reads and is kept: {}",
            lookup.key.unique_hash,
            lookup.key.hash_value(),
            if candidate.env.lacks_recorded_value(read_properties) {
                "the order of its program's other translations is relative to it"
            } else {
                "it was made where translation reads other values"
            }
        );
    }
}

/// Tries the records of one compute key, in pointer preference order within each layout.
/// An `AnyLayoutOnly` probe reports `ExactLayout` as soon as it sees layout-dependent instructions.
#[must_use]
pub fn restore_cached_compute_layouts(
    key: &ComputePipelineCacheKey,
    mut candidates: Vec<CachedComputeTranslation>,
    read_properties: u32,
    translate: TranslateCachedCompute<'_>,
) -> CachedComputeLoad {
    let mut load = CachedComputeLoad::default();
    let mut try_layout = |load: &mut CachedComputeLoad,
                          translations: &mut Vec<CachedComputeTranslation>,
                          scope: CachedComputeScope| {
        order_compute_translations(translations);
        let mut chosen = 0;
        let mut result = CachedComputeResult::Failed;
        while chosen < translations.len() {
            let env = &mut translations[chosen].env;
            result = translate(&record_lookup_key(key, env), env, scope);
            if result != CachedComputeResult::Failed {
                break;
            }
            chosen += 1;
        }
        if scope != CachedComputeScope::AnyLayoutOnly || result != CachedComputeResult::ExactLayout
        {
            load.layouts += 1;
            let incomplete_before = load.incomplete.len();
            let copies_before = load.copies.len();
            add_unchosen_compute_translations(
                translations,
                chosen,
                read_properties,
                &mut load.incomplete,
                &mut load.copies,
            );
            warn_kept_incomplete_translations(
                key,
                translations,
                chosen,
                read_properties,
                &load.incomplete[incomplete_before..],
                &load.copies[copies_before..],
            );
        }
        result
    };

    let Some(first) = candidates.first() else {
        return load;
    };
    let first_layout = record_lookup_key(key, &first.env);
    if candidates
        .iter()
        .all(|candidate| record_lookup_key(key, &candidate.env) == first_layout)
    {
        try_layout(&mut load, &mut candidates, CachedComputeScope::EitherLayout);
        return load;
    }
    // A shared pipeline keeps the original pointer preference across all its records.
    if try_layout(&mut load, &mut candidates, CachedComputeScope::AnyLayoutOnly)
        != CachedComputeResult::ExactLayout
    {
        return load;
    }
    candidates.sort_by_key(|candidate| candidate.record.begin);

    let mut group_indices: HashMap<ComputePipelineLookupKey, usize> = HashMap::new();
    let mut groups: Vec<Vec<CachedComputeTranslation>> = Vec::new();
    for candidate in candidates {
        let layout = record_lookup_key(key, &candidate.env);
        let index = *group_indices.entry(layout).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[index].push(candidate);
    }
    for translations in &mut groups {
        if try_layout(&mut load, translations, CachedComputeScope::ExactLayoutOnly)
            == CachedComputeResult::Cancelled
        {
            break;
        }
    }
    load
}

/// Adds the translations of a key that no load chooses on a host with these `read_properties`, once
/// `chosen` is the one that translated (the count when none did): those tried before it that lack a
/// recorded value (see `FileEnvironment::lacks_recorded_value`), and copies of an earlier record
/// that stays, which come after it in the order and fail wherever it fails. The first in the file
/// stays unless the next one kept binds the same pointers, as the order of the others is relative
/// to it. Others stay, those binding fewer pointers than the chosen one too: a device that can't
/// build that one (it binds more storage buffers than the device does) takes the next that builds.
pub fn add_unchosen_compute_translations(
    candidates: &[CachedComputeTranslation],
    chosen: usize,
    read_properties: u32,
    incomplete: &mut Vec<PipelineRecord>,
    copies: &mut Vec<PipelineRecord>,
) {
    if candidates.is_empty() {
        return;
    }
    let mut removed = vec![false; candidates.len()];
    for (removed, candidate) in removed.iter_mut().zip(candidates).take(chosen) {
        *removed = candidate.env.lacks_recorded_value(read_properties);
    }
    let mut file_order: Vec<usize> = (0..candidates.len()).collect();
    file_order.sort_by_key(|&index| candidates[index].record.begin);
    let first = file_order[0];
    let next = file_order.iter().copied().find(|&index| !removed[index]);
    if removed[first]
        && let Some(next) = next
        && candidates[next].env.mapped_storage_pointer_keys()
            != candidates[first].env.mapped_storage_pointer_keys()
    {
        removed[first] = false;
    }
    for (candidate, removed) in candidates.iter().zip(&removed) {
        if *removed {
            incomplete.push(candidate.record);
        }
    }
    // A copy has the same bytes as an earlier record kept, so they bind the same pointers and the
    // order tries the earlier one first. remove_pipelines checks the bytes again.
    for (position, &later) in file_order.iter().enumerate() {
        let record = &candidates[later].record;
        if removed[later] || later == chosen {
            continue;
        }
        let original = file_order[..position].iter().copied().find(|&index| {
            let kept = &candidates[index].record;
            !removed[index]
                && kept.hash == record.hash
                && kept.end - kept.begin == record.end - record.begin
        });
        if let Some(original) = original {
            removed[later] = true;
            let mut removed_copy = *record;
            removed_copy.copy_of = candidates[original].record.begin;
            copies.push(removed_copy);
        }
    }
}

/// A graphics record after one with the same key hash and stages, and where that one's key is
#[derive(Clone, Debug)]
pub struct DuplicateGraphicsRecord {
    pub record: PipelineRecord,
    pub first_key: u64,
}

/// Adds the duplicates whose key equals the first one's: the load builds only the first record of a
/// key. This reads the file without the cache's lock, which is fine: `remove_pipelines` removes a
/// duplicate only while it is still where the load read it, and as records are only ever appended,
/// cut off or removed, the first one before it is then unchanged as well.
pub fn add_equal_graphics_keys(
    filename: &Path,
    duplicates: &[DuplicateGraphicsRecord],
    records: &mut Vec<PipelineRecord>,
) {
    let Ok(file) = File::open(filename) else {
        return;
    };
    let mut file = BufReader::new(file);
    let mut read_key = |offset: u64| -> io::Result<GraphicsPipelineCacheKey> {
        file.seek(SeekFrom::Start(offset))?;
        GraphicsPipelineCacheKey::read(&mut file)
    };
    for DuplicateGraphicsRecord { record, first_key } in duplicates {
        // Once a read fails, C++'s stream stays failed and no later duplicate counts.
        let Ok(key) = read_key(record.end - GraphicsPipelineCacheKey::SIZE as u64) else {
            return;
        };
        let Ok(first) = read_key(*first_key) else {
            return;
        };
        if key == first {
            records.push(*record);
        }
    }
}

/// Adds the graphics records lacking a value the translator reads (with their key hashes) to
/// `removed`. Such a record never builds, and while its key is in `disk_pipelines` the pipeline
/// built when first needed is not recorded. Without a later record of its key, the key leaves
/// `disk_pipelines` so that the pipeline is recorded; a later record is no longer a duplicate, as
/// it takes the record's place once that is removed, so the key is recorded once however often
/// removing it fails.
pub fn add_incomplete_graphics(
    incomplete: &[(u64, PipelineRecord)],
    duplicates: &mut Vec<DuplicateGraphicsRecord>,
    disk_pipelines: &mut HashSet<u64>,
    removed: &mut Vec<PipelineRecord>,
) {
    for (hash, record) in incomplete {
        let before = duplicates.len();
        duplicates.retain(|duplicate| {
            duplicate.first_key != record.end - GraphicsPipelineCacheKey::SIZE as u64
        });
        if duplicates.len() == before {
            disk_pipelines.remove(hash);
        }
        removed.push(*record);
    }
}

/// A graphics record the background prebuild found incomplete (lacking a value the translator
/// reads): tombstoned, as the boot load does with those it builds, so that it isn't translated in
/// vain at every boot. Its pipeline's key hash then goes to `incomplete_prebuilds`, so that the
/// game's draw records the pipeline again; called under the lock the draw takes for that set, the
/// tombstone is queued before that record can be.
pub fn remove_incomplete_prebuild(
    writer: &CacheWriter,
    record_key: u64,
    pipeline_hash: u64,
    incomplete_prebuilds: &mut HashSet<u64>,
) {
    writer.append(RecordKind::Tombstone, record_key, &tombstone_payload(RecordKind::Graphics));
    incomplete_prebuilds.insert(pipeline_hash);
}
