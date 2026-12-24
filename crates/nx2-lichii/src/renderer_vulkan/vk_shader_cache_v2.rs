//! `video_core/renderer_vulkan/vk_shader_cache_v2` (.h and .cpp) of Lichii.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use crate::renderer_vulkan::vk_graphics_pipeline::GraphicsPipelineCacheKey;
use crate::renderer_vulkan::vk_pipeline_cache::ComputePipelineCacheKey;
use crate::renderer_vulkan::vk_pipeline_cache::vk_pipeline_cache_records::{
    PipelineKey, failure, load_used_pipelines,
};
use crate::shader_cache::shader_cache_v2::cache_file::{LogBuilder, WriteResult};
use crate::shader_cache::shader_cache_v2::cache_format::{
    ForEach, LogAppend, LogRecord, RecordKind, hash64, tombstone_payload,
};
use crate::shader_cache::shader_cache_v2::records::{
    MigratedRecord, ProgramRecord, UsedRecord, decode_used, encode_migrated, encode_used,
    program_key_of, relower_program_record,
};
use crate::shader_environment::pipeline_cache_files::{
    COMPATIBLE_VULKAN_PIPELINE_CACHE_VERSIONS, PIPELINE_CACHE_MAGIC,
    VULKAN_PIPELINE_CACHE_VERSION, versioned_pipeline_cache_path,
};
use crate::shader_environment::{
    NativeCodeReplacement, PipelineStream, check_compute_record, check_graphics_record,
    read_pipelines_unchanged, replace_pipeline_code,
};

/// The pipeline key a graphics or compute record (`serialize_pipeline_payload`) ends with, read
/// without the rest of it. None when the record is too short to hold one.
#[must_use]
pub fn pipeline_record_key<K: PipelineKey>(payload: &[u8]) -> Option<K> {
    let begin = payload.len().checked_sub(K::SIZE)?;
    Some(K::from_bytes(&payload[begin..]))
}

/// Clears the driver of a graphics key, which the v2 cache keeps out of its keys: a driver update
/// would leave every recorded pipeline unmatched.
pub const fn clear_driver_fields(key: &mut GraphicsPipelineCacheKey) {
    key.state.driver_id = 0;
    key.state.driver_version = 0;
}

/// The v2 record key of a compute pipeline record (`serialize_pipeline_payload`): a hash of all of
/// it. The translations rebuilt for one pipeline key stay beside each other, as in the old cache.
#[must_use]
pub fn compute_record_key(payload: &[u8]) -> u64 {
    hash64(payload, 0)
}

/// The v2 record key of a graphics pipeline record: its key's hash, driver cleared
#[must_use]
pub fn graphics_record_key(key: &GraphicsPipelineCacheKey) -> u64 {
    let mut cleared = *key;
    clear_driver_fields(&mut cleared);
    cleared.hash_value()
}

/// The used-list session key and time of a used list carried over: `age` sessions old
#[must_use]
pub const fn migrated_used_session_key(age: u8) -> u64 {
    0x4c58_5553_4544_0000 | age as u64 // "LXUSED"
}

#[must_use]
pub const fn migrated_used_session_time(age: u8) -> u64 {
    // Before every session of the log, which are timed in Unix nanoseconds
    0x100 - age as u64
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LegacyCacheMigration {
    /// The newest cache version migrated from
    pub version: Option<u32>,
    /// How many older caches were migrated
    pub sources: u32,
    pub graphics: u32,
    pub compute: u32,
    /// Records a later one of the same record key replaced
    pub collapsed: u32,
    /// Used-list entries carried over
    pub used: u32,
    /// There was a cache to migrate, but the log couldn't be written
    pub failed: bool,
}

impl LegacyCacheMigration {
    const FAILED: Self = Self {
        version: None,
        sources: 0,
        graphics: 0,
        compute: 0,
        collapsed: 0,
        used: 0,
        failed: true,
    };
}

struct Source {
    version: u32,
    path: PathBuf,
    size: u64,
    mtime: SystemTime,
    /// Its records are in the log
    read: bool,
    /// Key hash with the driver -> without
    rekeyed: HashMap<u64, u64>,
}

impl Source {
    fn unchanged(&self) -> bool {
        fs::metadata(&self.path).is_ok_and(|metadata| {
            metadata.len() == self.size
                && metadata.modified().is_ok_and(|mtime| mtime == self.mtime)
        })
    }
}

#[derive(Clone, Copy)]
struct LegacyRecord {
    source: usize,
    kind: RecordKind,
    key: u64,
    begin: u64,
    end: u64,
}

/// The records of a source as the two callbacks read them
struct LegacyRecords {
    source: usize,
    record_begin: u64,
    records: Vec<LegacyRecord>,
    rekeyed: HashMap<u64, u64>,
}

impl LegacyRecords {
    /// The bytes of the record the callback has read, from its start to the end of its key
    fn record_bytes(&mut self, file: &mut dyn PipelineStream) -> io::Result<(u64, Vec<u8>)> {
        let end = file.stream_position()?;
        let begin = self.record_begin;
        let mut bytes = vec![0; (end - begin) as usize];
        file.seek(SeekFrom::Start(begin))?;
        file.read_exact(&mut bytes)?;
        self.record_begin = end;
        Ok((begin, bytes))
    }

    fn add(&mut self, kind: RecordKind, key: u64, begin: u64) {
        let (source, end) = (self.source, self.record_begin);
        self.records.push(LegacyRecord { source, kind, key, begin, end });
    }
}

/// Starts the v2 `log` from every compatible Vulkan disk cache in `directory`
/// (the current version and the ones before it) and the used lists beside
/// them, unless the log exists. The caches are read oldest first, so a record of a key from a newer
/// cache replaces the same key in an older one; a newer cache holding a few pipelines therefore no
/// longer hides the larger caches before it. Graphics keys lose their driver fields; records
/// sharing a record key collapse into the newest one. A Migrated record names each source. The
/// older files are only read.
pub fn migrate_legacy_pipeline_cache(
    directory: &Path,
    log: &Path,
    max_used_age: u8,
) -> LegacyCacheMigration {
    let mut result = LegacyCacheMigration::default();
    if !matches!(log.try_exists(), Ok(false)) {
        return result;
    }
    // Every compatible cache there is, newest first. The newest one can be small, or hold the few
    // pipelines of a build that ran once, so stopping at the first one there would throw away the
    // caches the game actually filled.
    let versions = std::iter::once(VULKAN_PIPELINE_CACHE_VERSION)
        .chain(COMPATIBLE_VULKAN_PIPELINE_CACHE_VERSIONS);
    let mut sources: Vec<Source> = Vec::new();
    for version in versions {
        let path = versioned_pipeline_cache_path(directory, "vulkan", version);
        let Ok(metadata) = fs::metadata(&path) else {
            continue;
        };
        let (true, Ok(mtime)) = (metadata.is_file(), metadata.modified()) else {
            continue;
        };
        sources.push(Source {
            version,
            path,
            size: metadata.len(),
            mtime,
            read: false,
            rekeyed: HashMap::new(),
        });
    }
    if sources.is_empty() {
        return result;
    }

    let mut builder = LogBuilder::default();
    match builder.start(log) {
        WriteResult::Exists => return result, // Another emulator migrated it first
        WriteResult::Written => {}
        _ => return LegacyCacheMigration::FAILED,
    }

    // Each source is read twice. The first pass keeps only where each record lies and which key it
    // has, the oldest source first so that a record of a key from a newer source replaces the ones
    // before it. The second writes the kept records out as the bytes they are. A source, and a
    // copy of it, never sit in memory at once.
    let mut records: Vec<LegacyRecord> = Vec::new();
    // The record each key was last written by
    let mut last_of_key: HashMap<u64, usize> = HashMap::new();
    let mut newest_source = None;
    for (s, source) in sources.iter_mut().enumerate().rev() {
        let state = std::cell::RefCell::new(LegacyRecords {
            source: s,
            record_begin: (PIPELINE_CACHE_MAGIC.len() + size_of::<u32>()) as u64,
            records: Vec::new(),
            rekeyed: HashMap::new(),
        });
        let read = read_pipelines_unchanged(
            &source.path,
            source.version,
            &mut |file, env| {
                let key = ComputePipelineCacheKey::read(file)?;
                check_compute_record(&env, key.shared_memory_size, &key.workgroup_size)?;
                let mut state = state.borrow_mut();
                let (begin, bytes) = state.record_bytes(file)?;
                state.add(RecordKind::Compute, compute_record_key(&bytes), begin);
                Ok(())
            },
            &mut |file, envs| {
                let mut key = GraphicsPipelineCacheKey::read(file)?;
                check_graphics_record(&key.unique_hashes, envs.len())?;
                let mut state = state.borrow_mut();
                let (begin, _) = state.record_bytes(file)?;
                let hash = key.hash_value();
                clear_driver_fields(&mut key);
                state.rekeyed.insert(hash, key.hash_value());
                state.add(RecordKind::Graphics, key.hash_value(), begin);
                Ok(())
            },
        );
        if !read {
            continue; // Another file under that name
        }
        let state = state.into_inner();
        // A source read whole joins the older ones, its records replacing theirs by key
        for record in state.records {
            last_of_key.insert(record.key, records.len());
            records.push(record);
        }
        source.rekeyed = state.rekeyed;
        source.read = true;
        newest_source = Some(source.version);
    }
    if newest_source.is_none() {
        builder.discard();
        return result;
    }
    result.collapsed = (records.len() - last_of_key.len()) as u32;
    let mut graphics = vec![0; sources.len()];
    let mut compute = vec![0; sources.len()];
    for (i, record) in records.iter().enumerate() {
        if last_of_key[&record.key] != i {
            continue;
        }
        if record.kind == RecordKind::Graphics {
            graphics[record.source] += 1;
            result.graphics += 1;
        } else {
            compute[record.source] += 1;
            result.compute += 1;
        }
    }

    // A source another process wrote since the first pass no longer matches the offsets. Only the
    // sources read whole take part; one that wasn't is left out of the log as if it weren't there.
    if sources.iter().any(|source| source.read && !source.unchanged()) {
        builder.discard();
        return LegacyCacheMigration::FAILED;
    }
    let mut appended = true;
    let mut opened: Option<(usize, File)> = None;
    for (i, record) in records.iter().enumerate() {
        if last_of_key[&record.key] != i {
            continue;
        }
        if opened.as_ref().is_none_or(|(source, _)| *source != record.source) {
            let source = &sources[record.source];
            opened = source
                .unchanged()
                .then(|| File::open(&source.path).ok())
                .flatten()
                .map(|file| (record.source, file));
        }
        let mut bytes = vec![0; (record.end - record.begin) as usize];
        let read = opened.as_mut().is_some_and(|(_, file)| {
            file.seek(SeekFrom::Start(record.begin)).is_ok() && file.read_exact(&mut bytes).is_ok()
        });
        if !read {
            appended = false;
            break;
        }
        if record.kind == RecordKind::Graphics {
            // The key the record ends with is kept without the driver that built it
            let begin = bytes.len() - GraphicsPipelineCacheKey::SIZE;
            let mut key = GraphicsPipelineCacheKey::from_bytes(&bytes[begin..]);
            clear_driver_fields(&mut key);
            bytes[begin..].copy_from_slice(key.as_bytes());
        }
        appended = builder.append(record.kind, record.key, &bytes);
        if !appended {
            break;
        }
    }
    // A source written while its records were copied no longer holds the bytes the offsets were
    // taken from
    if !appended || sources.iter().any(|source| source.read && !source.unchanged()) {
        builder.discard();
        return LegacyCacheMigration::FAILED;
    }

    // The used lists saved beside each cache: a pipeline keeps its most recent use
    let mut merged_used: HashMap<u64, u8> = HashMap::new();
    let mut used_by_source = vec![0; sources.len()];
    for (source, used_by_source) in sources.iter().zip(&mut used_by_source) {
        if !source.read {
            continue; // Its records are not in the log, so its use of them is not either
        }
        let used = load_used_pipelines(
            &versioned_pipeline_cache_path(directory, "vulkan_used", source.version),
            max_used_age,
        );
        for (hash, age) in used {
            if let Some(&key) = source.rekeyed.get(&hash) {
                let entry = merged_used.entry(key).or_insert(age);
                *entry = (*entry).min(age);
                *used_by_source += 1;
            }
        }
    }
    let mut sessions: BTreeMap<u8, Vec<u64>> = BTreeMap::new();
    for (key, age) in &merged_used {
        sessions.entry(*age).or_default().push(*key);
    }
    for (age, mut pipelines) in sessions {
        pipelines.sort_unstable();
        let payload = encode_used(&UsedRecord {
            session_time: migrated_used_session_time(age),
            pipelines,
            ..Default::default()
        });
        appended &= builder.append(RecordKind::Used, migrated_used_session_key(age), &payload);
    }
    result.used = merged_used.len() as u32;

    // One record per source that made it into the log, naming the file it came from, oldest first
    let mut read_sources = 0;
    for (s, source) in sources.iter().enumerate().rev() {
        if !source.read {
            continue;
        }
        read_sources += 1;
        let name = source.path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let mtime = source.mtime.duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default();
        let migrated = MigratedRecord {
            source: name,
            source_size: source.size,
            source_mtime: mtime.as_nanos() as i64,
            source_version: source.version,
            graphics: graphics[s],
            compute: compute[s],
            used: used_by_source[s],
        };
        appended &= builder.append(
            RecordKind::Migrated,
            hash64(migrated.source.as_bytes(), 0),
            &encode_migrated(&migrated),
        );
    }
    if !appended {
        builder.discard();
        return LegacyCacheMigration::FAILED;
    }

    match builder.commit() {
        WriteResult::Written => {
            result.version = newest_source;
            result.sources = read_sources;
            result
        }
        WriteResult::Exists => LegacyCacheMigration::default(), // Another emulator migrated it first
        _ => LegacyCacheMigration::FAILED,
    }
}

/// A program this build lowers to other code than the build that recorded it
#[derive(Clone, Debug)]
pub struct RelinkedProgram {
    pub old_unique_hash: u64,
    /// What the old lowering made the environments' texture bound buffer (!0: the engine's)
    pub old_texture_bound: u32,
    /// Lowered by this build
    pub program: ProgramRecord,
}

/// Programs by the unique hash their pipeline records use
pub type RelinkedPrograms = HashMap<u64, RelinkedProgram>;

/// Programs of another build's lowering, lowered by this one
#[derive(Clone, Debug, Default)]
pub struct RevalidatedPrograms {
    /// Same code and texture bound buffer, possibly with a shorter native capture
    pub unchanged: Vec<ProgramRecord>,
    /// Other code or another texture bound buffer
    pub relinked: RelinkedPrograms,
    /// Raw Program keys replaced after recapture, even if their pipeline hashes did not move
    pub superseded_program_keys: Vec<u64>,
}

/// Lowers `programs` again, through `for_each` when given. A program this build can't lower is
/// in neither list: its pipeline records still match the build that recorded it.
#[must_use]
pub fn revalidate_program_records(
    programs: &[ProgramRecord],
    for_each: Option<ForEach<'_>>,
) -> RevalidatedPrograms {
    let relowered: Vec<Mutex<Option<ProgramRecord>>> =
        programs.iter().map(|_| Mutex::new(None)).collect();
    let relower = |index: usize| {
        *relowered[index].lock().expect("a program's slot") =
            relower_program_record(&programs[index]);
    };
    match for_each {
        Some(for_each) => for_each(programs.len(), &relower),
        None => (0..programs.len()).for_each(relower),
    }
    let mut result = RevalidatedPrograms::default();
    for (program, relowered) in programs.iter().zip(relowered) {
        let Some(relowered) = relowered.into_inner().expect("a program's slot") else {
            continue;
        };
        let shorter_capture = relowered.native.len() != program.native.len();
        if relowered.unique_hash == program.unique_hash
            && relowered.texture_bound == program.texture_bound
        {
            result.unchanged.push(relowered);
        } else if result.relinked.contains_key(&program.unique_hash) {
            continue;
        } else {
            result.relinked.insert(
                program.unique_hash,
                RelinkedProgram {
                    old_unique_hash: program.unique_hash,
                    old_texture_bound: program.texture_bound,
                    program: relowered,
                },
            );
        }
        if shorter_capture {
            result.superseded_program_keys.push(program_key_of(program));
        }
    }
    result
}

#[derive(Clone, Debug)]
pub struct RekeyedRecord {
    pub key: u64,
    pub payload: Vec<u8>,
}

fn store_key<K: PipelineKey>(payload: &mut [u8], key: &K) {
    let begin = payload.len() - K::SIZE;
    payload[begin..].copy_from_slice(key.as_bytes());
}

/// A graphics or compute record with the code and texture bound buffer of the relinked programs it
/// uses replaced and its pipeline key moved to their new unique hashes, recorded values kept.
/// None when it uses none of them, or a stage's texture bound buffer came from the engine and
/// can't be told now. An error for a damaged record, as from `read_pipeline_payload`.
pub fn rekey_pipeline_record(
    kind: RecordKind,
    payload: &[u8],
    programs: &RelinkedPrograms,
) -> io::Result<Option<RekeyedRecord>> {
    let replaced_any = std::cell::Cell::new(false);
    let mut replaced = replace_pipeline_code(payload, &|shader_hash, texture_bound| {
        let relinked = programs.get(&shader_hash)?;
        let program = &relinked.program;
        if program.texture_bound != !0 {
            replaced_any.set(true);
            return Some(NativeCodeReplacement {
                code: program.lowered_code.clone(),
                texture_bound: program.texture_bound,
            });
        }
        if relinked.old_texture_bound != !0 {
            return None; // The engine's value was never recorded
        }
        replaced_any.set(true);
        Some(NativeCodeReplacement { code: program.lowered_code.clone(), texture_bound })
    })?;
    if !replaced_any.get() {
        return Ok(None);
    }
    let hashes = &replaced.shader_hashes;
    if kind == RecordKind::Compute {
        let mut key = pipeline_record_key::<ComputePipelineCacheKey>(&replaced.payload)
            .filter(|key| hashes.len() == 1 && key.unique_hash == hashes[0].0)
            .ok_or_else(|| failure("Compute record key doesn't match its program"))?;
        key.unique_hash = hashes[0].1;
        store_key(&mut replaced.payload, &key);
        let key = compute_record_key(&replaced.payload);
        return Ok(Some(RekeyedRecord { key, payload: replaced.payload }));
    }
    let mut key = pipeline_record_key::<GraphicsPipelineCacheKey>(&replaced.payload)
        .ok_or_else(|| failure("Graphics record without a key"))?;
    check_graphics_record(&key.unique_hashes, hashes.len())?;
    let stages = key.unique_hashes.iter_mut().filter(|hash| **hash != 0);
    for (unique_hash, (old_hash, new_hash)) in stages.zip(hashes) {
        // Task and mesh stages hold their program's hash with the mesh state's mixed in.
        *unique_hash ^= old_hash ^ new_hash;
    }
    store_key(&mut replaced.payload, &key);
    Ok(Some(RekeyedRecord { key: graphics_record_key(&key), payload: replaced.payload }))
}

/// The records that move the graphics and compute records among `live` to the relinked
/// programs they use: each one's new record, then a tombstone for it when its key moved. Damaged
/// records are left alone. Stops early once `stop` is true.
#[must_use]
pub fn relink_pipeline_records(
    live: &[LogRecord<'_>],
    programs: &RelinkedPrograms,
    stop: Option<&dyn Fn() -> bool>,
) -> Vec<LogAppend> {
    let mut appends = Vec::new();
    if programs.is_empty() {
        return appends;
    }
    for record in live {
        if stop.is_some_and(|stop| stop()) {
            break;
        }
        if record.kind != RecordKind::Graphics && record.kind != RecordKind::Compute {
            continue;
        }
        // The boot load removes a damaged record
        let Ok(Some(rekeyed)) = rekey_pipeline_record(record.kind, record.payload, programs) else {
            continue;
        };
        let key = rekeyed.key;
        appends.push(LogAppend { kind: record.kind, key, payload: rekeyed.payload });
        if key != record.key {
            appends.push(LogAppend {
                kind: RecordKind::Tombstone,
                key: record.key,
                payload: tombstone_payload(record.kind),
            });
        }
    }
    appends
}

struct UsedSession {
    key: u64,
    used: UsedRecord,
}

/// The log's Used records, newest first
fn used_sessions(live: &[LogRecord<'_>]) -> Vec<UsedSession> {
    let mut sessions: Vec<UsedSession> = live
        .iter()
        .filter(|record| record.kind == RecordKind::Used)
        .filter_map(|record| {
            decode_used(record.payload).map(|used| UsedSession { key: record.key, used })
        })
        .collect();
    sessions.sort_by_key(|session| std::cmp::Reverse(session.used.session_time));
    sessions
}

/// Graphics key hashes the newest `max_age` sessions of the log's Used records used, with how many
/// sessions ago each was last used (as the old used list holds them). `expired` gets the record
/// keys of older sessions.
#[must_use]
pub fn used_pipelines_from_log(
    live: &[LogRecord<'_>],
    max_age: u8,
    expired: &mut Vec<u64>,
) -> HashMap<u64, u8> {
    let mut pipelines = HashMap::new();
    for (age, session) in used_sessions(live).iter().enumerate() {
        if age >= usize::from(max_age) {
            expired.push(session.key);
            continue;
        }
        for &hash in &session.used.pipelines {
            pipelines.entry(hash).or_insert(age as u8);
        }
    }
    pipelines
}

/// Compute key hashes the newest `max_age` sessions of the log's Used records used, with how many
/// sessions ago each was last used.
#[must_use]
pub fn used_compute_pipelines_from_log(live: &[LogRecord<'_>], max_age: u8) -> HashMap<u64, u8> {
    let mut pipelines = HashMap::new();
    for (age, session) in used_sessions(live).iter().take(usize::from(max_age)).enumerate() {
        for &hash in &session.used.compute_pipelines {
            pipelines.entry(hash).or_insert(age as u8);
        }
    }
    pipelines
}

/// The ages under the keys that the pipelines moved to: the most recent use of each
fn relink_used(used: &mut HashMap<u64, u8>, moved: &HashMap<u64, u64>) {
    let mut relinked: HashMap<u64, u8> = HashMap::new();
    for (key, &age) in used.iter() {
        let entry = relinked.entry(*moved.get(key).unwrap_or(key)).or_insert(age);
        *entry = (*entry).min(age);
    }
    *used = relinked;
}

/// Moves the keys of a session's list; whether any was moved
fn relink_session(pipelines: &mut Vec<u64>, moved: &HashMap<u64, u64>) -> bool {
    if !pipelines.iter().any(|key| moved.contains_key(key)) {
        return false;
    }
    for key in pipelines.iter_mut() {
        *key = *moved.get(key).unwrap_or(key);
    }
    pipelines.sort_unstable();
    pipelines.dedup();
    true
}

/// The Used records of the newest `max_age` sessions that name a graphics pipeline `appends`
/// (`relink_pipeline_records`) moved to another key, with the pipeline under its new key. `used`
/// (`used_pipelines_from_log`) moves the same way.
#[must_use]
pub fn relink_used_pipelines(
    live: &[LogRecord<'_>],
    appends: &[LogAppend],
    max_age: u8,
    used: &mut HashMap<u64, u8>,
    used_compute: Option<&mut HashMap<u64, u8>>,
) -> Vec<LogAppend> {
    // A graphics or compute record whose key moved is followed by the old key's tombstone.
    let mut moved: HashMap<u64, u64> = HashMap::new();
    let mut moved_compute: HashMap<u64, u64> = HashMap::new();
    let mut live_compute_by_key: HashMap<u64, &LogRecord<'_>> = HashMap::new();
    for record in live.iter().filter(|record| record.kind == RecordKind::Compute) {
        live_compute_by_key.entry(record.key).or_insert(record);
    }
    for pair in appends.windows(2) {
        let (append, tombstone) = (&pair[0], &pair[1]);
        if tombstone.kind != RecordKind::Tombstone {
            continue;
        }
        if append.kind == RecordKind::Graphics {
            moved.entry(tombstone.key).or_insert(append.key);
        } else if append.kind == RecordKind::Compute
            && let Some(old) = live_compute_by_key.get(&tombstone.key)
        {
            let old_key = pipeline_record_key::<ComputePipelineCacheKey>(old.payload);
            let new_key = pipeline_record_key::<ComputePipelineCacheKey>(&append.payload);
            if let (Some(old_key), Some(new_key)) = (old_key, new_key)
                && old_key.hash_value() != new_key.hash_value()
            {
                moved_compute.entry(old_key.hash_value()).or_insert(new_key.hash_value());
            }
        }
    }
    let mut result = Vec::new();
    if moved.is_empty() && moved_compute.is_empty() {
        return result;
    }
    if !moved.is_empty() {
        relink_used(used, &moved);
    }
    if let Some(used_compute) = used_compute
        && !moved_compute.is_empty()
    {
        relink_used(used_compute, &moved_compute);
    }

    for mut session in used_sessions(live).into_iter().take(usize::from(max_age)) {
        let graphics_changed = relink_session(&mut session.used.pipelines, &moved);
        let compute_changed =
            relink_session(&mut session.used.compute_pipelines, &moved_compute);
        if graphics_changed || compute_changed {
            result.push(LogAppend {
                kind: RecordKind::Used,
                key: session.key,
                payload: encode_used(&session.used),
            });
        }
    }
    result
}
