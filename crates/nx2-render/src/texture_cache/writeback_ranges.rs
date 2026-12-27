//! `video_core/texture_cache/writeback_ranges.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The ranges of guest memory a write-back of a GPU-written overlap leaves to newer data, and the
//! modification ticks of the data each range holds.

use crate::cache_types::DAddr;

/// A range [begin, end) of guest memory holding data of modification tick `tick`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickedRange {
    pub begin: DAddr,
    pub end: DAddr,
    pub tick: u64,
}
pub type TickedRanges = Vec<TickedRange>;

/// A write-back record: what the C++ templates ask of one.
pub trait Record {
    fn begin(&self) -> DAddr;
    fn end(&self) -> DAddr;
    fn tick(&self) -> u64;
    fn lost(&self) -> bool;
}

/// A write-back still waiting: what `KeepNewerBytes` asks of one.
pub trait Download {
    fn cpu_addr(&self) -> DAddr;
    fn size(&self) -> u64;
    fn tick(&self) -> u64;
    fn keep(&mut self) -> (&mut Vec<(DAddr, DAddr)>, &mut TickedRanges);
}

/// Ranges past which the ticked ranges of one write-back are merged.
pub const MAX_TICKED_RANGES: usize = 32;

/// Notes that [begin, end) holds data of modification tick `tick`: nothing when a range noted
/// before holds all of it at a tick at least as new, and the ranges it holds all of at a tick no
/// newer go. Past MAX_TICKED_RANGES, overlapping and touching ranges are merged, then the closest
/// ones, each merged range at the newest of their ticks (it may then protect bytes between them).
pub fn note_tick(ranges: &mut TickedRanges, begin: DAddr, end: DAddr, tick: u64) {
    if begin >= end
        || ranges.iter().any(|range| range.begin <= begin && end <= range.end && range.tick >= tick)
    {
        return;
    }
    ranges.retain(|range| !(begin <= range.begin && range.end <= end && range.tick <= tick));
    ranges.push(TickedRange { begin, end, tick });
    if ranges.len() <= MAX_TICKED_RANGES {
        return;
    }
    ranges.sort_by_key(|range| range.begin);
    let mut merged = TickedRanges::new();
    for range in ranges.iter() {
        match merged.last_mut() {
            Some(last) if range.begin <= last.end => {
                last.end = last.end.max(range.end);
                last.tick = last.tick.max(range.tick);
            }
            _ => merged.push(*range),
        }
    }
    while merged.len() > MAX_TICKED_RANGES {
        let mut closest = 0;
        for index in 1..merged.len() - 1 {
            if merged[index + 1].begin - merged[index].end
                < merged[closest + 1].begin - merged[closest].end
            {
                closest = index;
            }
        }
        merged[closest].end = merged[closest + 1].end;
        merged[closest].tick = merged[closest].tick.max(merged[closest + 1].tick);
        merged.remove(closest + 1);
    }
    *ranges = merged;
}

/// A write-back still waiting (cpu_addr, size, tick, keep, keep_ticks) keeps the bytes
/// [begin, end) that an image with newer contents (`tick`) wrote to guest memory meanwhile (it
/// lands later, over them otherwise). Bytes an image no newer wrote are the write-back's to land,
/// but those it keeps for other data now hold that image's.
pub fn keep_newer_bytes(download: &mut impl Download, begin: DAddr, end: DAddr, tick: u64) {
    let begin = begin.max(download.cpu_addr());
    let end = end.min(download.cpu_addr() + download.size());
    if begin >= end {
        return;
    }
    // The kept bytes are that image's: a guest read's downloads compare against its tick.
    let download_tick = download.tick();
    let (keep, keep_ticks) = download.keep();
    if download_tick >= tick {
        for &(keep_begin, keep_end) in keep.iter() {
            note_tick(keep_ticks, keep_begin.max(begin), keep_end.min(end), tick);
        }
        return;
    }
    note_tick(keep_ticks, begin, end, tick);
    if keep.iter().any(|range| range.0 <= begin && end <= range.1) {
        return;
    }
    keep.push((begin, end));
}

/// Write-back records per page past which records newer ones hold all of go, and past which the
/// oldest goes in any case.
pub const PAGE_RECORDS: usize = 8;
pub const MAX_PAGE_RECORDS: usize = 32;

/// Caps the write-back records (begin, end, tick, lost) of the page [page_begin, page_end). Past
/// PAGE_RECORDS, the oldest records whose bytes in the page records at least as new all hold go:
/// those protect the bytes from older write-backs as well. A lost record holds no landed bytes,
/// so it does not stand in for a landed one (append_newer_landed). Only past MAX_PAGE_RECORDS does
/// the oldest go regardless.
pub fn cap_page_records<R: Record>(records: &mut Vec<R>, page_begin: DAddr, page_end: DAddr) {
    let covered = |records: &Vec<R>, index: usize| {
        let record = &records[index];
        let begin = record.begin().max(page_begin);
        let end = record.end().min(page_end);
        let mut cover: Vec<(DAddr, DAddr)> = Vec::new();
        for (other, range) in records.iter().enumerate() {
            if other != index
                && range.tick() >= record.tick()
                && (record.lost() || !range.lost())
                && range.begin() < end
                && begin < range.end()
            {
                cover.push((range.begin().max(begin), range.end().min(end)));
            }
        }
        cover.sort_unstable();
        let mut cursor = begin;
        for &(cover_begin, cover_end) in &cover {
            if cover_begin > cursor {
                break;
            }
            cursor = cursor.max(cover_end);
        }
        cursor >= end
    };
    while records.len() > PAGE_RECORDS {
        let mut oldest = records.len();
        for index in 0..records.len() {
            if (oldest == records.len() || records[index].tick() < records[oldest].tick())
                && covered(records, index)
            {
                oldest = index;
            }
        }
        if oldest == records.len() {
            break;
        }
        records.remove(oldest);
    }
    if records.len() > MAX_PAGE_RECORDS {
        let mut oldest = 0;
        for index in 1..records.len() {
            if records[index].tick() < records[oldest].tick() {
                oldest = index;
            }
        }
        records.remove(oldest);
    }
}

/// Appends to `landed` what a write-back of [cpu_addr, cpu_addr + size) at modification tick
/// `tick` left in guest memory: its own bytes (all but the `keep` ranges it left as they were) at
/// its tick, and each range of `kept` at the tick of the data that range holds.
pub fn append_landed(
    landed: &mut Vec<TickedRange>,
    cpu_addr: DAddr,
    size: u64,
    tick: u64,
    keep: &[(DAddr, DAddr)],
    kept: &[TickedRange],
) {
    let mut sorted = keep.to_vec();
    sorted.sort_unstable();
    let end = cpu_addr + size;
    let mut cursor = cpu_addr;
    for &(keep_begin, keep_end) in &sorted {
        if keep_begin > cursor && cursor < end {
            landed.push(TickedRange { begin: cursor, end: keep_begin.min(end), tick });
        }
        cursor = cursor.max(keep_end);
    }
    if cursor < end {
        landed.push(TickedRange { begin: cursor, end, tick });
    }
    landed.extend_from_slice(kept);
}

/// Appends to `keep` the bytes of [begin, end) that the write-back records (begin, end, tick,
/// lost) newer than `tick` hold in guest memory: not a lost one's, whose data is gone, nor one
/// `waiting` says has yet to land (it lands over them later).
pub fn append_newer_landed<R: Record>(
    keep: &mut Vec<(DAddr, DAddr)>,
    records: &[R],
    begin: DAddr,
    end: DAddr,
    tick: u64,
    mut waiting: impl FnMut(&R) -> bool,
) {
    for record in records {
        if record.tick() > tick
            && !record.lost()
            && record.begin() < end
            && begin < record.end()
            && !waiting(record)
        {
            keep.push((record.begin().max(begin), record.end().min(end)));
        }
    }
}

/// Sorts the ranges [first, second) and merges those that overlap or touch.
pub fn merge_ranges(ranges: &mut Vec<(DAddr, DAddr)>) {
    ranges.sort_unstable();
    let mut merged: Vec<(DAddr, DAddr)> = Vec::new();
    for range in ranges.iter() {
        match merged.last_mut() {
            Some(last) if range.0 <= last.1 => last.1 = last.1.max(range.1),
            _ => merged.push(*range),
        }
    }
    *ranges = merged;
}
