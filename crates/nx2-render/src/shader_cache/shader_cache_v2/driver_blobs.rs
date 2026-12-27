//! `video_core/shader_cache_v2/driver_blobs` (.h and.cpp) (upstream reference): what the driver compiled, per pipeline, in a log of
//! its own beside the title's v2 log (DRIVER_FILE_NAME), framed and written the same way (cache_format). The file holds the
//! blobs of one device and driver, named by its DeviceIdentity record (key 0); a file of another identity is discarded
//! whole when it is opened. The v2 log is never touched.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use super::cache_file::{CompactLimit, read_log_file};
use super::cache_format::{
    FILE_HEADER_SIZE, HeaderStatus, LogRecord, RECORD_HASH_SIZE, RECORD_HEADER_SIZE, RecordKind,
    parse_record, record_size,
};
use super::cache_writer::{CacheWriter, WriterOptions, WrittenRecord};
use super::payload_io::{PayloadReader, PayloadWriter};
use crate::shader_environment::log::{log_info, log_warning};
use crate::shader_environment::pipeline_cache_files::{FileLock, pipeline_cache_lock_path};

/// VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR
const MAX_KEY_SIZE: u32 = 32;
/// How long closing waits for the last blobs and the compaction
const CLOSE_DRAIN: Duration = Duration::from_secs(60);

/// What a driver blob is valid for
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
}

#[cfg(unix)]
fn read_exact_at(file: &File, out: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut out: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !out.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(file, out, offset)? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            done => {
                offset += done as u64;
                out = &mut out[done..];
            }
        }
    }
    Ok(())
}

fn is_blob_kind(kind: RecordKind) -> bool {
    kind == RecordKind::GraphicsBinary || kind == RecordKind::ComputeBinary
}

fn put_bytes(out: &mut PayloadWriter, bytes: &[u8]) {
    out.put(bytes.len() as u32);
    out.put_span(bytes);
}

fn get_key(input: &mut PayloadReader<'_>) -> Option<Vec<u8>> {
    let size = input.get::<u32>().filter(|size| *size != 0 && *size <= MAX_KEY_SIZE)?;
    input.get_vector(u64::from(size))
}

#[must_use]
pub fn encode_identity(identity: &DeviceIdentity) -> Vec<u8> {
    let mut out = PayloadWriter::default();
    out.put(identity.vendor_id);
    out.put(identity.device_id);
    out.put(identity.driver_id);
    out.put(identity.driver_version);
    out.put_span(&identity.pipeline_cache_uuid);
    out.take()
}

#[must_use]
pub fn decode_identity(payload: &[u8]) -> Option<DeviceIdentity> {
    let mut input = PayloadReader::new(payload);
    let identity = DeviceIdentity {
        vendor_id: input.get()?,
        device_id: input.get()?,
        driver_id: input.get()?,
        driver_version: input.get()?,
        pipeline_cache_uuid: input.get_vector(16)?.try_into().ok()?,
    };
    input.at_end().then_some(identity)
}

/// `PipelineBinaries::Binary`
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipelineBinary {
    pub key: Vec<u8>,
    pub data: Vec<u8>,
}

/// The driver's binaries of one pipeline (VK_KHR_pipeline_binary): the payload of a
/// GraphicsBinary or ComputeBinary record keyed by the pipeline's v2 key
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipelineBinaries {
    /// The driver's key of the create info they were made from. The SPIR-V of a v2 key changes
    /// with the translator, so a create info with another key doesn't take them.
    pub pipeline_key: Vec<u8>,
    pub binaries: Vec<PipelineBinary>,
}

/// More binaries for one pipeline are taken for a damaged record
pub const MAX_PIPELINE_BINARIES: u32 = 64;

#[must_use]
pub fn encode_binaries(binaries: &PipelineBinaries) -> Vec<u8> {
    let mut out = PayloadWriter::default();
    put_bytes(&mut out, &binaries.pipeline_key);
    out.put(binaries.binaries.len() as u32);
    for binary in &binaries.binaries {
        put_bytes(&mut out, &binary.key);
        out.put(binary.data.len() as u64);
        out.put_span(&binary.data);
    }
    out.take()
}

#[must_use]
pub fn decode_binaries(payload: &[u8]) -> Option<PipelineBinaries> {
    let mut input = PayloadReader::new(payload);
    let pipeline_key = get_key(&mut input)?;
    let count =
        input.get::<u32>().filter(|count| *count != 0 && *count <= MAX_PIPELINE_BINARIES)?;
    let mut binaries = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let key = get_key(&mut input)?;
        let size = input.get::<u64>().filter(|size| *size != 0)?;
        binaries.push(PipelineBinary { key, data: input.get_vector(size)? });
    }
    input.at_end().then_some(PipelineBinaries { pipeline_key, binaries })
}

#[derive(Clone, Copy, Debug)]
pub struct DriverBlobOptions {
    /// Closing compacts the file when its live records take more than this...
    pub max_bytes: u64,
    /// ...down to this, keeping the blobs the session used or wrote first, then the newest
    pub target_bytes: u64,
    /// It also compacts when dead records take this much and a quarter of the file
    pub min_dead_bytes: u64,
    /// No blob is stored in a session once the file would take more than this, dead records
    /// included (full); closing then brings it back under max_bytes
    pub ceiling_bytes: u64,
    /// When above max_bytes, closing keeps every blob the session used or wrote up to this many
    /// bytes, past max_bytes and target_bytes if they need it: the limit follows what the game uses
    pub session_cap_bytes: u64,
    pub writer: WriterOptions,
}

impl Default for DriverBlobOptions {
    fn default() -> Self {
        Self {
            max_bytes: 512 << 20,
            target_bytes: 384 << 20,
            min_dead_bytes: 64 << 20,
            ceiling_bytes: 1 << 30,
            session_cap_bytes: 0,
            writer: WriterOptions::default(),
        }
    }
}

/// Counts since the store was opened
#[derive(Clone, Copy, Debug, Default)]
pub struct DriverBlobCounts {
    /// Blobs the file held when it was opened
    pub loaded: u64,
    /// Its size then
    pub loaded_bytes: u64,
    /// Pipelines built from stored blobs, this session's included
    pub used: u64,
    /// Stored blobs not taken: damaged, stale, or refused by the driver
    pub rejected: u64,
    /// Blobs queued for the file
    pub written: u64,
    pub written_bytes: u64,
}

/// Why the store started without the blobs the file held
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DriverBlobDiscard {
    #[default]
    None,
    /// They were made on another device or driver
    OtherIdentity,
    /// The file names no identity, or it is another format version's
    NoIdentity,
    /// Such a file couldn't be removed: the store stays off for the session
    Failed,
}

/// `DriverBlobStore::State`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum EntryState {
    /// In the file at `offset`
    #[default]
    Stored,
    /// In the file, but not to be used
    Rejected,
    /// Queued in this session
    Written,
}

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    offset: u64,
    payload_size: u32,
    /// Its records the writer hasn't put in the file yet
    queued: u32,
    state: EntryState,
    /// Used or written in this session
    used: bool,
    /// Stored in this session
    written: bool,
}

type EntryKey = (RecordKind, u64);

/// What the store's mutex guards
#[derive(Default)]
struct Guarded {
    index: HashMap<EntryKey, Entry>,
    reader: Option<Arc<File>>,
    active_reads: u32,
    /// The file's size with the blobs queued for it
    file_bytes: u64,
    /// Of those, the bytes compaction would remove
    dead_bytes: u64,
    closed: bool,
    writer: Option<CacheWriter>,
}

/// Shared with the writer thread, which reports what it has written
#[derive(Default)]
struct Shared {
    mutex: Mutex<Guarded>,
    reads_done: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Guarded> {
        self.mutex.lock().expect("the driver blobs")
    }

    /// The writer put these records in the file: the last queued payload of each pipeline is
    /// found from now on
    fn on_written(&self, records: &[WrittenRecord]) {
        let mut guarded = self.lock();
        for record in records {
            let Some(entry) = guarded.index.get_mut(&(record.kind, record.key)) else {
                continue;
            };
            if entry.queued == 0 {
                continue;
            }
            entry.queued -= 1;
            if entry.queued == 0 && entry.state == EntryState::Written {
                entry.offset = record.offset;
                entry.state = EntryState::Stored;
            }
        }
    }
}

/// A driver blob file. Any thread looks blobs up, rejects and stores them; the writer thread alone
/// writes the file. Only an index stays in memory: find reads the blob from the file.
pub struct DriverBlobStore {
    file: PathBuf,
    options: DriverBlobOptions,
    shared: Arc<Shared>,
    discarded: DriverBlobDiscard,
    loaded: u64,
    loaded_bytes: u64,
    used: AtomicU64,
    rejected: AtomicU64,
    written: AtomicU64,
    written_bytes: AtomicU64,
}

fn open_reader(file: &Path) -> Option<Arc<File>> {
    File::open(file).ok().map(Arc::new)
}

impl DriverBlobStore {
    #[must_use]
    pub fn new(file: PathBuf, identity: &DeviceIdentity, options: DriverBlobOptions) -> Self {
        let mut store = Self {
            file,
            options,
            shared: Arc::default(),
            discarded: DriverBlobDiscard::None,
            loaded: 0,
            loaded_bytes: 0,
            used: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            written: AtomicU64::new(0),
            written_bytes: AtomicU64::new(0),
        };
        {
            // Read without the lock, as the v2 log is: appends are complete records or a cut-off tail.
            let log = read_log_file(&store.file);
            let parsed = log.parsed(None);
            let mut same_identity = false;
            let mut has_identity = false;
            for record in &parsed.live {
                if record.kind == RecordKind::DeviceIdentity && record.key == 0 {
                    has_identity = true;
                    same_identity = decode_identity(record.payload) == Some(*identity);
                }
            }
            if parsed.header != HeaderStatus::Empty && !same_identity {
                store.discarded = if has_identity {
                    DriverBlobDiscard::OtherIdentity
                } else {
                    DriverBlobDiscard::NoIdentity
                };
                let lock =
                    FileLock::new(&pipeline_cache_lock_path(&store.file), Duration::ZERO, None);
                let removed = if lock.busy() {
                    Err("another emulator holds it".to_owned())
                } else {
                    fs::remove_file(&store.file).map_err(|error| error.to_string())
                };
                if let Err(error) = removed {
                    log_warning!(
                        "Driver blobs: can't remove {}, made for another device or driver: {error}",
                        store.file.display()
                    );
                    store.discarded = DriverBlobDiscard::Failed;
                    return store;
                }
            } else if same_identity {
                let mut guarded = store.shared.lock();
                for record in parsed.live.iter().filter(|record| is_blob_kind(record.kind)) {
                    let entry = Entry {
                        offset: record.offset,
                        payload_size: record.payload.len() as u32,
                        ..Entry::default()
                    };
                    guarded.index.insert((record.kind, record.key), entry);
                }
                store.loaded = guarded.index.len() as u64;
                store.loaded_bytes = parsed.stats.file_size;
                guarded.file_bytes = parsed.stats.file_size;
                guarded.dead_bytes = parsed.stats.dead_bytes;
                guarded.reader = open_reader(&store.file);
            }
        }
        let shared = store.shared.clone();
        let on_written = Box::new(move |records: &[WrittenRecord]| shared.on_written(records));
        let writer = CacheWriter::new(store.file.clone(), options.writer, Some(on_written));
        {
            let mut guarded = store.shared.lock();
            if store.discarded != DriverBlobDiscard::None || store.loaded_bytes == 0 {
                let payload = encode_identity(identity);
                writer.append(RecordKind::DeviceIdentity, 0, &payload);
                guarded.file_bytes =
                    u64::from(FILE_HEADER_SIZE) + record_size(payload.len() as u64);
            }
            guarded.writer = Some(writer);
        }
        store
    }

    /// False after DriverBlobDiscard::Failed: nothing is read or written.
    #[must_use]
    pub fn active(&self) -> bool {
        self.shared.lock().writer.is_some()
    }

    #[must_use]
    pub fn discarded(&self) -> DriverBlobDiscard {
        self.discarded
    }

    /// The stored payload of this pipeline, read from the file. None when there is none, or it is
    /// damaged (which counts as rejected). A payload stored in this session is found once the
    /// writer has put it in the file.
    #[must_use]
    pub fn find(&self, kind: RecordKind, key: u64) -> Option<Vec<u8>> {
        let (reader, offset, payload_size) = {
            let mut guarded = self.shared.lock();
            let entry = *guarded.index.get(&(kind, key))?;
            if guarded.closed || entry.state != EntryState::Stored {
                return None;
            }
            if guarded.reader.is_none() {
                // A new file: opened once it holds a blob of this session
                guarded.reader = open_reader(&self.file);
            }
            let reader = guarded.reader.clone()?;
            guarded.active_reads += 1;
            (reader, entry.offset, entry.payload_size)
        };

        let mut bytes = vec![0; (RECORD_HEADER_SIZE + payload_size + RECORD_HASH_SIZE) as usize];
        let read = read_exact_at(&reader, &mut bytes, offset).is_ok();
        let record = if read { parse_record(&bytes, offset) } else { None };
        let size = record
            .filter(|record| record.kind == kind && record.key == key)
            .map(|record| record.payload.len());
        {
            let mut guarded = self.shared.lock();
            if size.is_none() {
                if let Some(entry) = guarded.index.get_mut(&(kind, key))
                    && entry.state == EntryState::Stored
                    && entry.offset == offset
                {
                    entry.state = EntryState::Rejected;
                }
                self.rejected.fetch_add(1, Ordering::Relaxed);
            }
            guarded.active_reads -= 1;
            if guarded.active_reads == 0 && guarded.closed {
                self.shared.reads_done.notify_all();
            }
        }
        let size = size?;
        bytes.drain(..RECORD_HEADER_SIZE as usize);
        bytes.truncate(size);
        Some(bytes)
    }

    /// A pipeline was built from the payload find gave
    pub fn used(&self, kind: RecordKind, key: u64) {
        self.used.fetch_add(1, Ordering::Relaxed);
        if let Some(entry) = self.shared.lock().index.get_mut(&(kind, key)) {
            entry.used = true;
        }
    }

    /// The payload find gave can't be used: it isn't given again, and store replaces it.
    pub fn reject(&self, kind: RecordKind, key: u64) {
        self.rejected.fetch_add(1, Ordering::Relaxed);
        if let Some(entry) = self.shared.lock().index.get_mut(&(kind, key)) {
            entry.state = EntryState::Rejected;
        }
    }

    /// Queues the payload of a pipeline for the file, replacing a stored one. A pipeline stored in
    /// this session isn't stored again unless its payload was rejected.
    pub fn store(&self, kind: RecordKind, key: u64, payload: &[u8]) {
        let mut guard = self.shared.lock();
        let guarded = &mut *guard;
        let size = record_size(payload.len() as u64);
        let Some(writer) = &guarded.writer else {
            return;
        };
        if guarded.closed || guarded.file_bytes + size > self.options.ceiling_bytes {
            return;
        }
        if let Some(entry) = guarded.index.get(&(kind, key)) {
            if entry.written && entry.state != EntryState::Rejected {
                return;
            }
            guarded.dead_bytes += record_size(u64::from(entry.payload_size));
        }
        let entry = guarded.index.entry((kind, key)).or_default();
        entry.payload_size = payload.len() as u32;
        entry.state = EntryState::Written;
        entry.used = true;
        entry.written = true;
        entry.queued += 1;
        guarded.file_bytes += size;
        self.written.fetch_add(1, Ordering::Relaxed);
        self.written_bytes.fetch_add(size, Ordering::Relaxed);
        // Under the lock, so that close never ends the writer under it
        writer.append(kind, key, payload);
    }

    /// The file has reached ceiling_bytes: nothing more is stored this session.
    #[must_use]
    pub fn full(&self) -> bool {
        self.shared.lock().file_bytes >= self.options.ceiling_bytes
    }

    #[must_use]
    pub fn counts(&self) -> DriverBlobCounts {
        DriverBlobCounts {
            loaded: self.loaded,
            loaded_bytes: self.loaded_bytes,
            used: self.used.load(Ordering::Relaxed),
            rejected: self.rejected.load(Ordering::Relaxed),
            written: self.written.load(Ordering::Relaxed),
            written_bytes: self.written_bytes.load(Ordering::Relaxed),
        }
    }

    /// Writes the queued blobs, and compacts the file when it is due (see DriverBlobOptions). find
    /// gives nothing afterwards. Dropping the store calls it.
    pub fn close(&self) {
        let mut guarded = self.shared.lock();
        if guarded.closed || guarded.writer.is_none() {
            guarded.closed = true;
            return;
        }
        guarded.closed = true;
        while guarded.active_reads != 0 {
            guarded = self.shared.reads_done.wait(guarded).expect("the driver blobs");
        }
        guarded.reader = None;
        let writer = guarded.writer.take().expect("the writer of an open store");
        let mut max_bytes = self.options.max_bytes;
        let mut target_bytes = self.options.target_bytes;
        let used = || guarded.index.iter().filter(|(_, entry)| entry.used);
        if self.options.session_cap_bytes > max_bytes {
            // The device identity record is kept first
            let identity = record_size(encode_identity(&DeviceIdentity::default()).len() as u64);
            let blobs = used().map(|(_, entry)| record_size(u64::from(entry.payload_size)));
            let session_bytes = identity + blobs.sum::<u64>();
            target_bytes = target_bytes.max(session_bytes.min(self.options.session_cap_bytes));
            max_bytes = max_bytes.max(target_bytes);
        }
        let (file_bytes, dead_bytes) = (guarded.file_bytes, guarded.dead_bytes);
        if file_bytes > max_bytes
            || (dead_bytes >= self.options.min_dead_bytes && dead_bytes * 4 >= file_bytes)
        {
            let first: HashSet<EntryKey> = used().map(|(key, _)| *key).collect();
            log_info!(
                "Driver blobs: compacting {} ({file_bytes} bytes, {dead_bytes} of them dead)",
                self.file.display()
            );
            let rank = move |record: &LogRecord<'_>| {
                if record.kind == RecordKind::DeviceIdentity {
                    0
                } else if first.contains(&(record.kind, record.key)) {
                    1
                } else {
                    2
                }
            };
            writer.compact(CompactLimit { max_bytes, target_bytes, rank: Some(Box::new(rank)) });
        }
        drop(guarded);
        if !writer.drain(CLOSE_DRAIN) {
            log_warning!("Driver blobs: {} isn't written yet", self.file.display());
        }
    }
}

impl Drop for DriverBlobStore {
    fn drop(&mut self) {
        self.close();
    }
}
