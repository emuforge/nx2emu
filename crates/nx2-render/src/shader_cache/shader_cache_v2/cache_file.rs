//! `video_core/shader_cache_v2/cache_file` (.h and.cpp) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::cache_format::{
    FILE_HEADER_SIZE, ForEach, HeaderStatus, LogRecord, ParsedLog, RECORD_ALIGNMENT,
    RECORD_HASH_SIZE, RECORD_HEADER_SIZE, RecordKind, encode_file_header, encode_record, parse_log,
    parse_record, record_size,
};
use crate::shader_environment::log::log_error;
use crate::shader_environment::pipeline_cache_files::{
    FileLock, pipeline_cache_lock_path, with_suffix,
};

/// How many bytes LogBuilder writes at once
const WRITE_CHUNK: usize = 4 * 1024 * 1024;

/// A log read into memory. C++ keeps the parsed log beside the bytes it points into; here
/// [`LogFile::parsed`] makes it from them.
#[derive(Default)]
pub struct LogFile {
    pub bytes: Vec<u8>,
}

impl LogFile {
    #[must_use]
    pub fn parsed(&self, for_each: Option<ForEach<'_>>) -> ParsedLog<'_> {
        parse_log(&self.bytes, for_each)
    }
}

fn file_size(file: &Path) -> u64 {
    fs::metadata(file).map_or(0, |metadata| metadata.len())
}

fn try_lock(file: &Path) -> FileLock {
    FileLock::new(&pipeline_cache_lock_path(file), Duration::ZERO, None)
}

/// Writes `bytes` to a temporary file, commits it to the disk and renames it over `file`
fn replace_file(file: &Path, bytes: &[u8]) -> WriteResult {
    let temporary = with_suffix(file, ".tmp");
    let write = || -> std::io::Result<()> {
        let mut target = File::create(&temporary)?;
        target.write_all(bytes)?;
        // The rename can reach the disk before the data: commit the data first.
        target.sync_all()?;
        fs::rename(&temporary, file)
    };
    match write() {
        Ok(()) => WriteResult::Written,
        Err(error) => {
            log_error!("Failed to write shader cache {}: {error}", file.display());
            let _ = fs::remove_file(&temporary);
            WriteResult::Failed
        }
    }
}

#[must_use]
pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |time| time.as_secs())
}

/// Reads the whole log without its lock: records are only appended under it, and the reader
/// ignores one cut off by an append still in progress. A missing file reads as empty.
#[must_use]
pub fn read_log_file(file: &Path) -> LogFile {
    let mut bytes = Vec::new();
    if let Ok(mut stream) = File::open(file) {
        // Cut short when reading fails: the records before are whole.
        let _ = stream.read_to_end(&mut bytes);
    }
    LogFile { bytes }
}

/// The payload of the record of `kind` and `key` that a read of the log found at `offset`, read
/// again from the file the same way. None when the file no longer holds it there intact (a
/// compaction rewrote it).
#[must_use]
pub fn read_record_payload(
    file: &Path,
    kind: RecordKind,
    key: u64,
    offset: u64,
    payload_size: u64,
) -> Option<Vec<u8>> {
    let size = u64::from(RECORD_HEADER_SIZE) + payload_size + u64::from(RECORD_HASH_SIZE);
    let mut bytes = vec![0; size as usize];
    let mut stream = File::open(file).ok()?;
    stream.seek(SeekFrom::Start(offset)).ok()?;
    stream.read_exact(&mut bytes).ok()?;
    let record = parse_record(&bytes, offset)?;
    if record.kind != kind || record.key != key || record.payload.len() as u64 != payload_size {
        return None;
    }
    bytes.drain(..RECORD_HEADER_SIZE as usize);
    bytes.truncate(payload_size as usize);
    Some(bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteResult {
    Written,
    /// Another process holds the log's lock
    Busy,
    /// A write failed; the file is as it was
    Failed,
    /// The file is another format version's, and stays as it is
    OtherVersion,
    /// LogBuilder::start found the log there already
    Exists,
}

/// Appends encoded records (encode_record) holding the log's lock, which is tried once. The file
/// and its header are created when missing, a damaged header is written again, and a record cut
/// off by a crash is padded to the next record boundary first. Once written, `records_offset`
/// (when given) is where the first of them begins in the file.
pub fn append_to_log(file: &Path, records: &[u8], records_offset: Option<&mut u64>) -> WriteResult {
    // Without locks on this file system (the lock is neither held nor busy) it goes on as the
    // other caches do there.
    let lock = try_lock(file);
    if lock.busy() {
        return WriteResult::Busy;
    }
    let size = file_size(file);
    if size < u64::from(FILE_HEADER_SIZE) {
        // New, or cut off within its header before any record was written
        let mut bytes = encode_file_header(unix_now()).to_vec();
        bytes.extend(records);
        if File::create(file).and_then(|mut target| target.write_all(&bytes)).is_ok() {
            if let Some(records_offset) = records_offset {
                *records_offset = u64::from(FILE_HEADER_SIZE);
            }
            return WriteResult::Written;
        }
        log_error!("Failed to create shader cache {}", file.display());
        return WriteResult::Failed;
    }
    {
        let mut header = [0; FILE_HEADER_SIZE as usize];
        if File::open(file).and_then(|mut source| source.read_exact(&mut header)).is_err() {
            return WriteResult::Failed;
        }
        match parse_log(&header, None).header {
            HeaderStatus::OtherVersion => return WriteResult::OtherVersion,
            HeaderStatus::Damaged => {
                // The records check themselves and stay
                let fresh = encode_file_header(unix_now());
                let target = OpenOptions::new().read(true).write(true).open(file);
                if target.and_then(|mut target| target.write_all(&fresh)).is_err() {
                    return WriteResult::Failed;
                }
            }
            HeaderStatus::Valid | HeaderStatus::Empty => {}
        }
    }
    // A record cut off by a crash leaves the end off a record boundary.
    let padding = size.next_multiple_of(u64::from(RECORD_ALIGNMENT)) - size;
    let mut bytes = vec![0; padding as usize];
    bytes.extend(records);
    let target = OpenOptions::new().append(true).open(file);
    if target.and_then(|mut target| target.write_all(&bytes)).is_ok() {
        if let Some(records_offset) = records_offset {
            *records_offset = size + padding;
        }
        return WriteResult::Written;
    }
    // Cut off what was written (a full disk), so that the next records follow complete ones.
    let _ = OpenOptions::new().write(true).open(file).and_then(|target| target.set_len(size));
    log_error!("Failed to append to shader cache {}", file.display());
    WriteResult::Failed
}

/// Bounds what compact_log keeps. While the live records take more than `max_bytes` (as written
/// again), only `target_bytes` of them are kept: those of the lowest rank first, the newest first
/// within a rank. The kept records stay in the order of the file.
pub struct CompactLimit {
    pub max_bytes: u64,
    pub target_bytes: u64,
    pub rank: Option<Box<dyn Fn(&LogRecord<'_>) -> u32 + Send>>,
}

impl Default for CompactLimit {
    fn default() -> Self {
        Self { max_bytes: !0, target_bytes: !0, rank: None }
    }
}

/// Rewrites the log with only its live records: to a temporary file that is committed to the disk
/// and renamed over it. Holding the log's lock, tried once, so that it never runs while another
/// process reads it under the lock or writes it.
#[must_use]
pub fn compact_log(file: &Path, limit: &CompactLimit) -> WriteResult {
    let lock = try_lock(file);
    if !lock.held() {
        return WriteResult::Busy;
    }
    let log = read_log_file(file);
    let parsed = log.parsed(None);
    match parsed.header {
        HeaderStatus::Empty => return WriteResult::Written,
        HeaderStatus::OtherVersion => return WriteResult::OtherVersion,
        HeaderStatus::Valid | HeaderStatus::Damaged => {}
    }
    let created = if parsed.created_unix != 0 { parsed.created_unix } else { unix_now() };
    let mut bytes = encode_file_header(created).to_vec();
    let size_of = |record: &LogRecord<'_>| record_size(record.payload.len() as u64);
    let live_bytes: u64 = parsed.live.iter().map(size_of).sum();
    let mut kept: Vec<&LogRecord<'_>> = parsed.live.iter().collect();
    if live_bytes > limit.max_bytes {
        let rank = |record: &LogRecord<'_>| limit.rank.as_ref().map_or(0, |rank| rank(record));
        kept.sort_by(|a, b| rank(a).cmp(&rank(b)).then(b.offset.cmp(&a.offset)));
        let mut total = 0;
        let mut count = 0;
        while count < kept.len() && total + size_of(kept[count]) <= limit.target_bytes {
            total += size_of(kept[count]);
            count += 1;
        }
        kept.truncate(count);
        kept.sort_by_key(|record| record.offset);
    }
    for record in kept {
        encode_record(&mut bytes, record.kind, record.key, record.payload, record.flags);
    }
    replace_file(file, &bytes)
}

/// Writes a log that a caller produces record by record, holding the log's lock and a temporary
/// file from start until commit. A log made from a large source therefore costs one record of
/// memory, not the whole source written out twice.
#[derive(Default)]
pub struct LogBuilder {
    file: PathBuf,
    temporary: Option<PathBuf>,
    lock: Option<FileLock>,
    target: Option<File>,
    buffer: Vec<u8>,
    /// Set once a write failed
    failed: bool,
}

impl LogBuilder {
    /// Opens the temporary file beside `file`; `Written` once it is open. `Exists` when the log is
    /// there already, `Busy` when another process holds its lock, `Failed` when the temporary file
    /// can't be written.
    pub fn start(&mut self, file: &Path) -> WriteResult {
        let lock = try_lock(file);
        if lock.busy() {
            return WriteResult::Busy;
        }
        if !matches!(file.try_exists(), Ok(false)) {
            return WriteResult::Exists;
        }
        let temporary = with_suffix(file, ".migrating");
        let Ok(target) = File::create(&temporary) else {
            return WriteResult::Failed;
        };
        self.file = file.to_owned();
        self.temporary = Some(temporary);
        self.lock = Some(lock);
        self.target = Some(target);
        self.buffer = encode_file_header(unix_now()).to_vec();
        self.buffer.reserve(WRITE_CHUNK);
        WriteResult::Written
    }

    /// Encodes and buffers a record, writing it once a chunk has piled up. False once a write has
    /// failed, and on every call after that.
    pub fn append(&mut self, kind: RecordKind, key: u64, payload: &[u8]) -> bool {
        if self.failed {
            return false;
        }
        encode_record(&mut self.buffer, kind, key, payload, 0);
        if self.buffer.len() < WRITE_CHUNK {
            return true;
        }
        let written =
            self.target.as_mut().is_some_and(|target| target.write_all(&self.buffer).is_ok());
        self.failed = !written;
        self.buffer.clear();
        written
    }

    /// Writes what is left, commits it to the disk and renames it over the log, unless that exists
    /// by then. The builder is spent afterwards.
    pub fn commit(&mut self) -> WriteResult {
        let (false, Some(mut target)) = (self.failed, self.target.take()) else {
            self.discard();
            return WriteResult::Failed;
        };
        // The rename can reach the disk before the data: commit the data first.
        if target.write_all(&self.buffer).and_then(|()| target.sync_all()).is_err() {
            self.discard();
            return WriteResult::Failed;
        }
        self.buffer.clear();
        drop(target);
        if !matches!(self.file.try_exists(), Ok(false)) {
            self.discard();
            return WriteResult::Exists;
        }
        let temporary = self.temporary.clone().expect("the file of a started log");
        if let Err(error) = fs::rename(temporary, &self.file) {
            log_error!("Failed to write shader cache {}: {error}", self.file.display());
            self.discard();
            return WriteResult::Failed;
        }
        self.temporary = None;
        self.lock = None;
        WriteResult::Written
    }

    /// Drops the temporary file, leaving the log as it was. Called on drop too.
    pub fn discard(&mut self) {
        let Some(temporary) = self.temporary.take() else {
            return;
        };
        self.target = None;
        let _ = fs::remove_file(temporary);
        self.buffer.clear();
        self.lock = None;
    }
}

impl Drop for LogBuilder {
    fn drop(&mut self) {
        self.discard();
    }
}
