//! `video_core/shader_cache_v2/cache_format` (.h and.cpp) (upstream reference).
//!
//! File header (32 bytes): the magic, u32 format version, u32 header size, u64 creation time (Unix seconds), u32 CRC-32
//! of the bytes before it, u32 zero.
//! Record, at an 8-byte aligned offset: u32 magic, u16 kind, u16 flags, u32 payload size, u64 key, u32 CRC-32 of the
//! bytes before it; the payload; the payload's hash seeded with the kind and key; zeros up to the next 8-byte boundary.
//!
//! The latest record of a (kind, key) wins. A tombstone record removes the earlier record of its key and of the kind its
//! payload names. Kinds this build does not know are kept as they are.
//!
//! The upstream reference hashes with XXH3-64. Here it is CityHash64, which the crate has anyway: the file is only this crate's, and has
//! its own magic.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::shader_environment::cityhash::city_hash64_with_seed;

pub const FILE_MAGIC: [u8; 8] = *b"NXSHCACH";
pub const FORMAT_VERSION: u32 = 2;
pub const FILE_HEADER_SIZE: u32 = 32;
pub const RECORD_MAGIC: u32 = 0x5243_584C;
pub const RECORD_HEADER_SIZE: u32 = 24;
pub const RECORD_HASH_SIZE: u32 = 8;
pub const RECORD_ALIGNMENT: u32 = 8;
/// A larger payload is taken for a damaged size
pub const MAX_PAYLOAD_SIZE: u32 = 256 << 20;

/// A word with constants, as a file can hold any kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RecordKind(pub u16);

#[allow(non_upper_case_globals)]
impl RecordKind {
    pub const Program: Self = Self(1);
    pub const Graphics: Self = Self(2);
    pub const Compute: Self = Self(3);
    pub const Tombstone: Self = Self(4);
    pub const Used: Self = Self(5);
    pub const Migrated: Self = Self(6);
    /// Driver blob files (driver_blobs): the device the file is for, and the binaries of the
    /// pipeline with the record's key
    pub const DeviceIdentity: Self = Self(7);
    pub const GraphicsBinary: Self = Self(8);
    pub const ComputeBinary: Self = Self(9);
}

/// Bytes a record with a payload of this size takes in the file
#[must_use]
pub const fn record_size(payload_size: u64) -> u64 {
    (RECORD_HEADER_SIZE as u64 + payload_size + RECORD_HASH_SIZE as u64)
        .next_multiple_of(RECORD_ALIGNMENT as u64)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeaderStatus {
    #[default]
    Valid,
    /// No bytes at all
    Empty,
    /// Cut short, or not a valid header: nothing in the file can be trusted
    Damaged,
    /// Another format version's file, never changed by this build
    OtherVersion,
}

/// A record to append to a log
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogAppend {
    pub kind: RecordKind,
    pub key: u64,
    pub payload: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
pub struct LogRecord<'a> {
    pub kind: RecordKind,
    pub flags: u16,
    pub key: u64,
    /// Where the record begins in the file
    pub offset: u64,
    /// Into the bytes that were parsed
    pub payload: &'a [u8],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LogStats {
    pub file_size: u64,
    /// Well-formed records, tombstones included
    pub records: u64,
    /// Records no later record replaces or removes
    pub live: u64,
    /// Replaced by a later record of their kind and key, or removed
    pub superseded: u64,
    pub tombstones: u64,
    /// Damaged record headers, each followed by a scan for the next record
    pub bad_headers: u64,
    /// Records dropped because their payload doesn't match its hash
    pub bad_payloads: u64,
    /// Bytes passed over while scanning for the next record
    pub skipped_bytes: u64,
    /// A record cut off at the end of the file
    pub torn_tail_bytes: u64,
    /// Bytes compaction would remove
    pub dead_bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct ParsedLog<'a> {
    pub header: HeaderStatus,
    pub created_unix: u64,
    /// The live records in the order of the file
    pub live: Vec<LogRecord<'a>>,
    pub stats: LogStats,
}

/// Calls its task with every index below its count, on any threads, and returns once every call
/// returned. A call left out is made by the caller of the task instead.
pub type ForEach<'a> = &'a dyn Fn(usize, &(dyn Fn(usize) + Sync));

fn load_u16(bytes: &[u8], offset: u64) -> u16 {
    let at = offset as usize;
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}
fn load_u32(bytes: &[u8], offset: u64) -> u32 {
    let at = offset as usize;
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}
fn load_u64(bytes: &[u8], offset: u64) -> u64 {
    let at = offset as usize;
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"))
}

/// `boost::crc_32_type`
fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = crc >> 1 ^ (0xedb8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

fn payload_hash(kind: u16, key: u64, payload: &[u8]) -> u64 {
    hash64(payload, key ^ u64::from(kind) << 48)
}

struct RecordHeader {
    kind: u16,
    flags: u16,
    payload_size: u32,
    key: u64,
}

/// The record header at `offset` (which leaves room for one), when it is intact
fn read_record_header(bytes: &[u8], offset: u64) -> Option<RecordHeader> {
    let at = offset as usize;
    if load_u32(bytes, offset) != RECORD_MAGIC
        || load_u32(bytes, offset + 20) != crc32(&bytes[at..at + 20])
    {
        return None;
    }
    let header = RecordHeader {
        kind: load_u16(bytes, offset + 4),
        flags: load_u16(bytes, offset + 6),
        payload_size: load_u32(bytes, offset + 8),
        key: load_u64(bytes, offset + 12),
    };
    (header.kind != 0 && header.payload_size <= MAX_PAYLOAD_SIZE).then_some(header)
}

/// The next 8-byte aligned offset from `offset` holding an intact record header, else the size
fn find_record(bytes: &[u8], mut offset: u64) -> u64 {
    while offset + u64::from(RECORD_HEADER_SIZE) <= bytes.len() as u64 {
        if read_record_header(bytes, offset).is_some() {
            return offset;
        }
        offset += u64::from(RECORD_ALIGNMENT);
    }
    bytes.len() as u64
}

fn payload_intact(bytes: &[u8], offset: u64, kind: u16, key: u64, payload: &[u8]) -> bool {
    load_u64(bytes, offset + u64::from(RECORD_HEADER_SIZE) + payload.len() as u64)
        == payload_hash(kind, key, payload)
}

/// Walks the records after the file header, passing each one whose payload `intact` takes
/// for intact to `on_record` with the bytes it takes in the file, and counts what it passes over
fn walk_records<'a>(
    bytes: &'a [u8],
    stats: &mut LogStats,
    mut intact: impl FnMut(u64, &RecordHeader, &'a [u8]) -> bool,
    mut on_record: impl FnMut(&mut LogStats, u64, &RecordHeader, &'a [u8], u64),
) {
    let end = bytes.len() as u64;
    let header_size = u64::from(RECORD_HEADER_SIZE);
    let mut offset = u64::from(FILE_HEADER_SIZE);
    while offset < end {
        let left = end - offset;
        if left < header_size {
            stats.torn_tail_bytes = left;
            break;
        }
        let Some(header) = read_record_header(bytes, offset) else {
            stats.bad_headers += 1;
            let next = find_record(bytes, offset + u64::from(RECORD_ALIGNMENT));
            stats.skipped_bytes += next - offset;
            offset = next;
            continue;
        };
        // The padding of the last record may be cut off.
        let framed = header_size + u64::from(header.payload_size) + u64::from(RECORD_HASH_SIZE);
        if framed > left {
            let next = find_record(bytes, offset + u64::from(RECORD_ALIGNMENT));
            if next == end {
                stats.torn_tail_bytes = left;
                break;
            }
            // Cut off by a crash, then appended to
            stats.bad_payloads += 1;
            stats.skipped_bytes += next - offset;
            offset = next;
            continue;
        }
        let begin = (offset + header_size) as usize;
        let payload = &bytes[begin..begin + header.payload_size as usize];
        if !intact(offset, &header, payload) {
            stats.bad_payloads += 1;
            let next = find_record(bytes, offset + u64::from(RECORD_ALIGNMENT));
            stats.skipped_bytes += next - offset;
            offset = next;
            continue;
        }
        let size = record_size(u64::from(header.payload_size)).min(left);
        on_record(stats, offset, &header, payload, size);
        offset += size;
    }
}

/// The hash of `bytes`
#[must_use]
pub fn hash64(bytes: &[u8], seed: u64) -> u64 {
    city_hash64_with_seed(bytes, seed)
}

#[must_use]
pub fn encode_file_header(created_unix: u64) -> [u8; FILE_HEADER_SIZE as usize] {
    let mut header = [0; FILE_HEADER_SIZE as usize];
    header[..8].copy_from_slice(&FILE_MAGIC);
    header[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&FILE_HEADER_SIZE.to_le_bytes());
    header[16..24].copy_from_slice(&created_unix.to_le_bytes());
    let crc = crc32(&header[..24]);
    header[24..28].copy_from_slice(&crc.to_le_bytes());
    header
}

/// Appends one framed record to `out`, which must end at an 8-byte boundary of the file.
pub fn encode_record(out: &mut Vec<u8>, kind: RecordKind, key: u64, payload: &[u8], flags: u16) {
    let mut header = [0; RECORD_HEADER_SIZE as usize];
    header[..4].copy_from_slice(&RECORD_MAGIC.to_le_bytes());
    header[4..6].copy_from_slice(&kind.0.to_le_bytes());
    header[6..8].copy_from_slice(&flags.to_le_bytes());
    header[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    header[12..20].copy_from_slice(&key.to_le_bytes());
    let crc = crc32(&header[..20]);
    header[20..].copy_from_slice(&crc.to_le_bytes());
    let end = out.len() + record_size(payload.len() as u64) as usize;
    out.extend(header);
    out.extend(payload);
    out.extend(payload_hash(kind.0, key, payload).to_le_bytes());
    out.resize(end, 0);
}

/// The payload of a tombstone for the record of this kind (its key is the record's key)
#[must_use]
pub fn tombstone_payload(kind: RecordKind) -> Vec<u8> {
    kind.0.to_le_bytes().to_vec()
}

/// The record at the start of `bytes` (read from the file at `offset`), when its header and
/// payload are intact. Its payload points into `bytes`.
#[must_use]
pub fn parse_record(bytes: &[u8], offset: u64) -> Option<LogRecord<'_>> {
    if bytes.len() < RECORD_HEADER_SIZE as usize {
        return None;
    }
    let header = read_record_header(bytes, 0)?;
    let begin = RECORD_HEADER_SIZE as usize;
    let end = begin + header.payload_size as usize;
    if end + RECORD_HASH_SIZE as usize > bytes.len() {
        return None;
    }
    let payload = &bytes[begin..end];
    if load_u64(bytes, end as u64) != payload_hash(header.kind, header.key, payload) {
        return None;
    }
    let kind = RecordKind(header.kind);
    Some(LogRecord { kind, flags: header.flags, key: header.key, offset, payload })
}

/// Reads a whole log held in memory. Takes any input: a damaged record header is
/// skipped by scanning for the next valid one, a record whose payload doesn't match its hash is
/// dropped alone, and a record cut off at the end is ignored. With `for_each`, the payload hashes
/// are checked on its threads; the result is the same.
#[must_use]
pub fn parse_log<'a>(bytes: &'a [u8], for_each: Option<ForEach<'_>>) -> ParsedLog<'a> {
    let mut log = ParsedLog::default();
    let mut stats = LogStats { file_size: bytes.len() as u64, ..LogStats::default() };
    if bytes.is_empty() {
        log.header = HeaderStatus::Empty;
        return log;
    }
    if bytes.len() < FILE_HEADER_SIZE as usize {
        log.header = HeaderStatus::Damaged;
        stats.torn_tail_bytes = bytes.len() as u64;
        stats.dead_bytes = bytes.len() as u64;
        log.stats = stats;
        return log;
    }
    if bytes[..8] == FILE_MAGIC && load_u32(bytes, 24) == crc32(&bytes[..24]) {
        if load_u32(bytes, 8) != FORMAT_VERSION {
            log.header = HeaderStatus::OtherVersion;
            log.stats = stats;
            return log;
        }
        log.header = if load_u32(bytes, 12) == FILE_HEADER_SIZE {
            HeaderStatus::Valid
        } else {
            HeaderStatus::Damaged
        };
        log.created_unix = load_u64(bytes, 16);
    } else {
        // The records check themselves: a damaged file header loses none of them.
        log.header = HeaderStatus::Damaged;
    }

    struct Entry<'a> {
        record: LogRecord<'a>,
        size: u64,
        live: bool,
    }
    let mut entries: Vec<Entry<'a>> = Vec::new();
    let mut latest: HashMap<(u16, u64), usize> = HashMap::new();

    // Hashes checked on the threads of for_each, for the records found where every payload is
    // taken for intact. The walk below checks those it finds anywhere else itself.
    struct Checked<'a> {
        offset: u64,
        payload: &'a [u8],
        kind: u16,
        key: u64,
        /// 0 not checked, 1 intact, 2 damaged
        intact: AtomicU8,
    }
    let mut checked: Vec<Checked<'a>> = Vec::new();
    if let Some(for_each) = for_each {
        walk_records(
            bytes,
            &mut LogStats::default(),
            |_, _, _| true,
            |_, offset, header, payload, _| {
                let intact = AtomicU8::new(0);
                checked.push(Checked {
                    offset,
                    payload,
                    kind: header.kind,
                    key: header.key,
                    intact,
                });
            },
        );
        let chunks = checked.len().min(256);
        let records = &checked;
        for_each(chunks, &|chunk| {
            let end = (chunk + 1) * records.len() / chunks;
            for record in &records[chunk * records.len() / chunks..end] {
                let intact =
                    payload_intact(bytes, record.offset, record.kind, record.key, record.payload);
                record.intact.store(if intact { 1 } else { 2 }, Ordering::Relaxed);
            }
        });
    }
    walk_records(
        bytes,
        &mut stats,
        |offset, header, payload| {
            if let Ok(at) = checked.binary_search_by_key(&offset, |record| record.offset) {
                match checked[at].intact.load(Ordering::Relaxed) {
                    0 => {}
                    intact => return intact == 1,
                }
            }
            payload_intact(bytes, offset, header.kind, header.key, payload)
        },
        |stats, offset, header, payload, size| {
            let mut remove = |target: (u16, u64)| {
                if let Some(at) = latest.remove(&target) {
                    entries[at].live = false;
                }
            };
            stats.records += 1;
            let kind = RecordKind(header.kind);
            if kind == RecordKind::Tombstone {
                stats.tombstones += 1;
                stats.dead_bytes += size;
                if payload.len() == size_of::<u16>() {
                    remove((load_u16(payload, 0), header.key));
                }
            } else {
                let id = (header.kind, header.key);
                remove(id);
                latest.insert(id, entries.len());
                let record =
                    LogRecord { kind, flags: header.flags, key: header.key, offset, payload };
                entries.push(Entry { record, size, live: true });
            }
        },
    );

    for entry in &entries {
        if entry.live {
            log.live.push(entry.record);
        } else {
            stats.superseded += 1;
            stats.dead_bytes += entry.size;
        }
    }
    stats.live = log.live.len() as u64;
    stats.dead_bytes += stats.skipped_bytes + stats.torn_tail_bytes;
    log.stats = stats;
    log
}
