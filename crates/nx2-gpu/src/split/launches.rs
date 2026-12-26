//! The compute launches that the back will start, so that the front knows where they write and
//! what semaphore values they release before the back comes to them (`FrontQmdView` in
//! `video_core/front_qmd.h` and `FrontNoteUpload` in `engines/kepler_compute.cpp` of Lichii).
//!
//! Includes `BeginAttempt`/`RollbackAttempt`/`CommitAttempt`, a `waiting`/`ValuedLate` retry
//! queue, chained `ReadPatched` (up to 8 queued inline uploads over a QMD), and full QMD release
//! value/reduction-base tracking (`NoteRelease` / `WordAt`).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{HashSet, VecDeque};

use super::writes::{Landing, SemaphoreWrite, Writes};
use crate::memory_manager::{DAddr, GPUVAddr, MemoryManager};
use crate::native_qmd::{Descriptor, Host, NativeQmdScheduler, reduce_semaphore};
use crate::nx2::Semaphores;
use crate::renderer::View;

/// `MaxUploadBytes`.
const LARGEST_UPLOAD: u64 = 2048;
/// How many inline QMDs and uploads are kept.
const INLINE: usize = 256;
const UPLOADS: usize = 512;
/// Maximum queued waiting signals before falling back to next takeover.
const MAX_WAITING: usize = 4096;
/// Uploads that are put together for one read, at most.
const CHAIN: usize = 8;
const QMD_BYTES: usize = 256;
/// The bytes of a place in [`Writes`].
const GRANULE: u64 = 256;

/// `InlineWrite`: a QMD in a list, which the back writes to memory.
struct Inline {
    device: DAddr,
    position: u64,
    qmd: Descriptor,
    overwritten: bool,
}

/// `KeptUpload`: data in a list, which the back writes to memory.
struct Upload {
    space: u32,
    at: GPUVAddr,
    bytes: Vec<u8>,
    position: u64,
    /// The last write to its places before it.
    before: u64,
}

/// A QMD release recorded during a front attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Release {
    pub address: GPUVAddr,
    pub payload: u32,
    pub flags: u32,
}

impl Release {
    pub const fn size(self) -> u64 {
        if self.flags >> 30 == 0 { 16 } else { 4 }
    }
}

/// A signal queued to be valued late once `retry_after` has been executed by the back.
struct WaitingSignal {
    position: u64,
    space: u32,
    address: GPUVAddr,
    argument: u32,
    inline_qmd: Option<Descriptor>,
}

/// What the front needs for reading memory as the back will.
#[derive(Clone, Copy)]
pub(super) struct Eye<'a> {
    pub memory: MemoryManager<'a>,
    /// The number of the address space.
    pub space: u32,
    pub writes: &'a Writes,
    pub view: &'a dyn View,
    /// How far the back is.
    pub ran: u64,
}

impl Eye<'_> {
    /// `MemoryWritesTarget`.
    fn target(&self, at: GPUVAddr, size: u64) -> u64 {
        let runs = self.memory.runs(at, size as usize).0.into_iter();
        let targets = runs.map(|(place, part)| self.writes.memory_target(place, part.len() as u64));
        targets.max().unwrap_or(0)
    }
}

/// What a valued signal does.
#[derive(Default)]
pub(super) struct Signalled {
    /// Releases triggered by launches in this signal (with payload & flags for `NoteRelease`).
    pub releases: Vec<Release>,
    /// Where launches write. `None` when that is not known.
    pub places: Option<Vec<(DAddr, u64)>>,
}

/// Outcome of `Launches::signal`.
pub(super) enum SignalResult {
    /// Valued immediately; caller notes releases and places.
    Valued(Signalled),
    /// Delayed into the `waiting` queue (table preserved!); caller calls `note_unnoted_releases`
    /// and treats writer as unplaced.
    Waiting,
    /// Table lost; caller calls `note_unnoted_releases` and treats writer as unplaced.
    Lost,
}

/// `QmdBase`: how accurately the front knows the word a QMD reduction or maximum combines with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BaseKind {
    ExactNote,
    ExactMemory,
    LowerBound,
    Diverted,
    Unknown,
}

#[derive(Clone, Copy)]
struct Base {
    value: u32,
    kind: BaseKind,
}

impl Base {
    const fn exact(self) -> bool {
        matches!(self.kind, BaseKind::ExactNote | BaseKind::ExactMemory)
    }
}

/// `FrontQmdView`: one for all channels, as they share the back's table.
#[derive(Default)]
pub(super) struct Launches {
    table: NativeQmdScheduler,
    /// `synced`: the table is as the back's will be.
    is_known: bool,
    inline: VecDeque<Inline>,
    uploads: VecDeque<Upload>,
    waiting: VecDeque<WaitingSignal>,
    retry_after: u64,
    late_reads: HashSet<u64>,
    /// Late releases collected during `catch_up` for the caller to place into `Writes`.
    late_writes: Vec<(GPUVAddr, u64, u64)>,
}

impl Launches {
    #[cfg(test)]
    pub const fn is_known(&self) -> bool {
        self.is_known
    }

    pub fn is_current(&self) -> bool {
        self.is_known && self.waiting.is_empty()
    }

    /// `TakeOver`: the back did everything that was sent, and this is its table.
    pub fn take_over(&mut self, table: NativeQmdScheduler) {
        self.table = table;
        self.is_known = true;
        self.clear_waiting();
    }

    /// `Lose`.
    pub fn lose(&mut self) {
        self.is_known = false;
        self.clear_waiting();
    }

    fn clear_waiting(&mut self) {
        self.waiting.clear();
        self.late_reads.clear();
        self.retry_after = 0;
    }

    /// Drains any late-valued release ranges so the caller can place them into `Writes`.
    pub fn take_late_writes(&mut self) -> Vec<(GPUVAddr, u64, u64)> {
        std::mem::take(&mut self.late_writes)
    }

    /// `NoteInlineWrite`. `releases` are those of the launches that the same method starts, which come after.
    pub fn note_inline(
        &mut self,
        memory: MemoryManager<'_>,
        device: DAddr,
        qmd: Descriptor,
        position: u64,
        releases: &[Release],
    ) {
        if releases
            .iter()
            .any(|&release| overlaps(memory, (release.address, release.size()), device))
        {
            return;
        }
        if self.inline.len() == INLINE {
            self.inline.pop_front();
        }
        self.inline.push_back(Inline { device, position, qmd, overwritten: false });
    }

    /// Marks any inline QMD written at `position` that overlaps `[device, device + size)` as overwritten.
    pub fn mark_inline_overwritten(&mut self, position: u64, device: DAddr, size: u64) {
        for written in self.inline.iter_mut().rev() {
            if written.position != position {
                break;
            }
            if written.device < device + size && device < written.device + QMD_BYTES as u64 {
                written.overwritten = true;
            }
        }
    }

    /// `ReadPatched`: reads memory as the back will find it. `false` when the front cannot tell.
    /// Returns `Ok(())` on success, `Err(Some(target))` when retryable after `target`, or
    /// `Err(None)` on hard loss (GPU-written / unmapped / written after `position`).
    fn read_checked(
        &self,
        eye: &Eye<'_>,
        at: GPUVAddr,
        position: u64,
        out: &mut [u8],
    ) -> Result<(), Option<u64>> {
        let size = out.len();
        let Some(device) = eye.memory.runs(at, size).0.whole(size) else { return Err(None) };
        if eye.view.may_be_gpu_written(device, size as u64) {
            return Err(None);
        }
        let target = eye.writes.memory_target(device, size as u64);
        if target > position {
            // Written after the signal was sent: memory may hold a newer value than the back saw.
            return Err(None);
        }
        let mut last = target;
        let granule = at & !(GRANULE - 1);
        let (mut chain, mut base, mut covered) = (Vec::new(), None, false);
        while last > eye.ran {
            if chain.len() == CHAIN {
                return Err(Some(target));
            }
            let place = device & !(GRANULE - 1);
            let write = self.inline.binary_search_by_key(&last, |write| write.position);
            let write = write.ok().map(|i| &self.inline[i]);
            if at + size as u64 <= granule + GRANULE
                && let Some(write) =
                    write.filter(|write| write.device == place && !write.overwritten)
            {
                base = Some(&write.qmd);
                break;
            }
            let upload = self.uploads.binary_search_by_key(&last, |upload| upload.position);
            let Some(upload) = upload.ok().map(|i| &self.uploads[i]) else {
                return Err(Some(target));
            };
            if upload.space != eye.space {
                return Err(Some(target));
            }
            // Lichii `front_qmd.h:174-184, 578`: a queued upload that covers `[at, at + size)`
            // completely determines all requested bytes without walking older writes (or requiring
            // `[at, at + size)` to stay within one 256-byte granule).
            if upload.at <= at && upload.at + upload.bytes.len() as u64 >= at + size as u64 {
                chain.push(upload);
                covered = true;
                break;
            }
            if at + size as u64 > granule + GRANULE
                || !(upload.at < granule + GRANULE
                    && granule < upload.at + upload.bytes.len() as u64)
            {
                return Err(Some(target));
            }
            chain.push(upload);
            last = upload.before;
        }
        let from = (at - granule) as usize;
        if !covered {
            match base {
                Some(qmd) => {
                    let bytes: Vec<u8> = qmd.iter().flat_map(|word| word.to_le_bytes()).collect();
                    out.copy_from_slice(&bytes[from..from + size]);
                }
                None if !eye.memory.read_block_unsafe(at, out) => return Err(None),
                None => {}
            }
        }
        for upload in chain.into_iter().rev() {
            let end = upload.at + upload.bytes.len() as u64;
            let (first, end) = (upload.at.max(at), end.min(at + size as u64));
            if first < end {
                let bytes = &upload.bytes[(first - upload.at) as usize..(end - upload.at) as usize];
                out[(first - at) as usize..(end - at) as usize].copy_from_slice(bytes);
            }
        }
        Ok(())
    }

    fn read(&self, eye: &Eye<'_>, at: GPUVAddr, out: &mut [u8]) -> bool {
        self.read_checked(eye, at, u64::MAX, out).is_ok()
    }

    /// Retries any waiting signals in order once the back has reached `retry_after`.
    fn catch_up(&mut self, eye: &Eye<'_>) {
        while let Some(first) = self.waiting.front() {
            if first.space != eye.space || eye.ran < self.retry_after {
                return;
            }
            let pos = first.position;
            let addr = first.address;
            let arg = first.argument;
            let inline = first.inline_qmd;
            match self.attempt(eye, pos, addr, arg, inline.as_ref(), true) {
                AttemptOutcome::Valued { done, reads } => {
                    for read_addr in reads {
                        if let Some(dev) = eye.memory.gpu_to_cpu_address(read_addr) {
                            self.late_reads.insert(dev >> 8);
                        }
                    }
                    for rel in done.releases {
                        self.late_writes.push((rel.address, rel.size(), pos));
                    }
                    self.waiting.pop_front();
                    self.retry_after = 0;
                }
                AttemptOutcome::RetryAfter(target) => {
                    self.retry_after = target;
                    return;
                }
                AttemptOutcome::Lost => {
                    self.lose();
                    return;
                }
            }
        }
        self.late_reads.clear();
    }

    fn enqueue_wait(
        &mut self,
        position: u64,
        space: u32,
        address: GPUVAddr,
        argument: u32,
        inline: Option<&Descriptor>,
    ) -> SignalResult {
        if self.waiting.len() >= MAX_WAITING {
            self.lose();
            return SignalResult::Lost;
        }
        self.waiting.push_back(WaitingSignal {
            position,
            space,
            address,
            argument,
            inline_qmd: inline.copied(),
        });
        SignalResult::Waiting
    }

    /// `FrontQmdView::Signal`: values the signal at `position` on the front table, or queues it in
    /// `waiting` (preserving the table via `rollback_attempt`) when an earlier write hasn't landed.
    pub fn signal(
        &mut self,
        eye: &Eye<'_>,
        position: u64,
        address: GPUVAddr,
        argument: u32,
        inline: Option<&Descriptor>,
    ) -> SignalResult {
        if self.is_known {
            self.catch_up(eye);
        }
        if !self.is_known {
            return SignalResult::Lost;
        }
        if !self.waiting.is_empty() {
            return self.enqueue_wait(position, eye.space, address, argument, inline);
        }
        match self.attempt(eye, position, address, argument, inline, false) {
            AttemptOutcome::Valued { done, .. } => SignalResult::Valued(done),
            AttemptOutcome::RetryAfter(target) => {
                self.retry_after = target;
                self.enqueue_wait(position, eye.space, address, argument, inline)
            }
            AttemptOutcome::Lost => {
                self.lose();
                SignalResult::Lost
            }
        }
    }

    fn attempt(
        &mut self,
        eye: &Eye<'_>,
        position: u64,
        address: GPUVAddr,
        argument: u32,
        inline: Option<&Descriptor>,
        late: bool,
    ) -> AttemptOutcome {
        let mapping_change = eye.writes.last_mapping_change();
        if mapping_change > position {
            return AttemptOutcome::Lost;
        }
        if eye.ran < mapping_change {
            return AttemptOutcome::RetryAfter(mapping_change);
        }
        let mut table = std::mem::take(&mut self.table);
        table.begin_attempt();
        let done =
            Signalled { releases: Vec::new(), places: if late { None } else { Some(Vec::new()) } };
        let inline_pair = inline.map(|qmd| (address, qmd));
        let mut attempt = Attempt {
            launches: self,
            eye,
            position,
            inline: inline_pair,
            done,
            reads: Vec::new(),
            late,
            failure: None,
        };
        let _ = table.signal(address, argument, &mut attempt);
        let Attempt { done, reads, mut failure, .. } = attempt;
        if failure.is_none() && late {
            // Check whether any release of this late signal writes into a QMD read by this or
            // an earlier late signal.
            let clashes = reads.iter().any(|&qmd_addr| {
                eye.memory.gpu_to_cpu_address(qmd_addr).is_some_and(|dev| {
                    done.releases.iter().any(|r| overlaps(eye.memory, (r.address, r.size()), dev))
                })
            }) || done.releases.iter().any(|r| {
                eye.memory.runs(r.address, r.size() as usize).0.into_iter().any(|(dev, part)| {
                    let end = dev + part.len() as u64 - 1;
                    self.late_reads.contains(&(dev >> 8)) || self.late_reads.contains(&(end >> 8))
                })
            });
            if clashes {
                failure = Some(AttemptFailure::Lost);
            }
        }
        let outcome = match failure {
            None => {
                table.commit_attempt();
                AttemptOutcome::Valued { done, reads }
            }
            Some(AttemptFailure::RetryAfter(target)) => {
                table.rollback_attempt();
                AttemptOutcome::RetryAfter(target)
            }
            Some(AttemptFailure::Lost) => {
                table.rollback_attempt();
                AttemptOutcome::Lost
            }
        };
        self.table = table;
        outcome
    }
}

/// Context for noting QMD semaphore releases into `Writes`.
pub(super) struct ReleaseContext<'a> {
    pub writes: &'a mut Writes,
    pub launches: &'a mut Launches,
    pub semaphores: &'a Semaphores,
    pub view: &'a dyn View,
    pub memory: MemoryManager<'a>,
    pub position: u64,
    pub ran: u64,
    pub fenced_landed: u64,
}

/// `FrontQmdView::NoteRelease` + `WordAt`: notes a QMD launch's semaphore release with exact
/// payload/reduction/maximum/4-word tracking into `Writes`.
pub(super) fn note_release(ctx: &mut ReleaseContext<'_>, release: Release) {
    let flags = release.flags;
    let four_words = (flags >> 30) == 0;
    let reduction = (flags & (1 << 26)) != 0;
    let maximum = !reduction && !four_words && (flags & (1 << 19)) != 0;
    let size = if four_words { 16 } else { 4 };
    let device = ctx.memory.gpu_to_cpu_address(release.address);
    // Lichii `front_qmd.h:650` + `gpu_split.cpp:671`: plain and 4-word QMD releases are
    // fence-flagged reports (`Landing::Fenced`); reductions and maxima run in `SignalFence`
    // operations (`FenceLanding() == Landing::Back` at Normal GPU accuracy).
    let landing = if reduction || maximum { Landing::Back } else { Landing::Fenced };
    let base = match device {
        Some(dev) if reduction || maximum => {
            word_at(ctx, release.address, dev, landing == Landing::Fenced)
        }
        _ => Base { value: 0, kind: BaseKind::Unknown },
    };
    ctx.memory.for_each_submapped_device_range(release.address, size as usize, |place, len| {
        ctx.writes.note_semaphore_range(place, len as u64, ctx.position);
    });
    let Some(device) = device else { return };
    ctx.launches.mark_inline_overwritten(ctx.position, device, size);
    let position = ctx.position;
    let ran = ctx.ran;
    let fenced_landed = ctx.fenced_landed;
    let mut note = |word: DAddr, payload: u32, known: bool, at_least: bool| {
        ctx.writes.note_semaphore(
            word,
            SemaphoreWrite {
                position,
                payload,
                known,
                at_least,
                fenced: landing == Landing::Fenced,
            },
            ran,
            fenced_landed,
        );
    };
    if reduction {
        let op = (flags >> 20) & 7;
        let is_signed = ((flags >> 24) & 1) != 0;
        let keeps_bound = !is_signed && (op == 1 || op == 2);
        if base.exact() || (keeps_bound && base.kind == BaseKind::LowerBound) {
            note(
                device,
                reduce_semaphore(op, is_signed, base.value, release.payload),
                true,
                !base.exact(),
            );
        } else {
            note(device, 0, false, false);
        }
    } else if four_words {
        note(device, release.payload, true, false);
        note(device + 4, 0, true, false);
        ctx.writes.note_unknown_writes(
            device + 8,
            8,
            position,
            landing,
            false,
            (ran, fenced_landed),
        );
    } else if maximum {
        let bound = base.exact() || base.kind == BaseKind::LowerBound;
        let val = if bound { base.value.max(release.payload) } else { release.payload };
        note(device, val, true, !base.exact());
    } else {
        note(device, release.payload, true, false);
    }
}

/// `FrontQmdView::WordAt`: determines the base word the back will find before combining a QMD
/// reduction or maximum release.
fn word_at(ctx: &ReleaseContext<'_>, address: GPUVAddr, device: DAddr, fenced: bool) -> Base {
    if ctx
        .memory
        .space
        .and_then(|s| s.syncpoints())
        .is_some_and(|p| address >= p.0 && address < p.0 + 0x1000)
        || ctx.semaphores.diverts(device)
    {
        return Base { value: 0, kind: BaseKind::Diverted };
    }
    // Lichii `puller.cpp:593`: a queued non-diverted mirror release writes guest memory at
    // `device`, so QMD reductions cannot take stale guest memory as their base until it lands.
    if ctx.writes.mirror_semaphore(device, ctx.ran, ctx.fenced_landed).is_some() {
        return Base { value: 0, kind: BaseKind::Unknown };
    }
    let target = ctx.writes.other_target(device, 4);
    let queued = ctx.writes.semaphore(device, ctx.ran, ctx.fenced_landed);
    if let Some(q) = queued
        && !(q.fenced && ctx.ran >= q.position)
    {
        if q.known && q.position >= target && (!q.fenced || fenced) {
            return Base {
                value: q.payload,
                kind: if q.at_least { BaseKind::LowerBound } else { BaseKind::ExactNote },
            };
        }
        return Base { value: 0, kind: BaseKind::Unknown };
    }
    if ctx.view.may_be_gpu_written(device, 4) || ctx.ran < target {
        return Base { value: 0, kind: BaseKind::Unknown };
    }
    let exact = queued.is_none() && ctx.writes.unnoted_releases_landed(ctx.fenced_landed);
    Base {
        value: ctx.memory.read_u32(address),
        kind: if exact { BaseKind::ExactMemory } else { BaseKind::LowerBound },
    }
}

enum AttemptFailure {
    RetryAfter(u64),
    Lost,
}

enum AttemptOutcome {
    Valued { done: Signalled, reads: Vec<GPUVAddr> },
    RetryAfter(u64),
    Lost,
}

/// `ReleasedInto`, for one release: whether it writes into the QMD at `device`.
fn overlaps(memory: MemoryManager<'_>, (at, size): (GPUVAddr, u64), device: DAddr) -> bool {
    let mut runs = memory.runs(at, size as usize).0.into_iter();
    runs.any(|(place, part)| {
        place < device + QMD_BYTES as u64 && device < place + part.len() as u64
    })
}

/// `Attempt`.
struct Attempt<'a> {
    launches: &'a Launches,
    eye: &'a Eye<'a>,
    position: u64,
    inline: Option<(GPUVAddr, &'a Descriptor)>,
    done: Signalled,
    reads: Vec<GPUVAddr>,
    late: bool,
    failure: Option<AttemptFailure>,
}

impl Host for Attempt<'_> {
    fn read(&mut self, address: u64) -> Option<Descriptor> {
        let memory = self.eye.memory;
        if self.failure.is_some() || !memory.is_fully_mapped_range(address, QMD_BYTES) {
            return None;
        }
        let device = memory.gpu_to_cpu_address(address)?;
        let is_released = self
            .done
            .releases
            .iter()
            .any(|&release| overlaps(memory, (release.address, release.size()), device));
        if is_released {
            self.failure = Some(AttemptFailure::Lost);
            return None;
        }
        let qmd = match self.inline {
            Some((place, qmd)) if place == address => *qmd,
            _ => {
                let mut bytes = [0; QMD_BYTES];
                match self.launches.read_checked(self.eye, address, self.position, &mut bytes) {
                    Ok(()) => {
                        let word = |at: usize| u32::from_le_bytes(bytes.as_chunks::<4>().0[at]);
                        std::array::from_fn(word)
                    }
                    Err(Some(target)) => {
                        self.failure = Some(AttemptFailure::RetryAfter(target));
                        return None;
                    }
                    Err(None) => {
                        self.failure = Some(AttemptFailure::Lost);
                        return None;
                    }
                }
            }
        };
        self.reads.push(address);
        Some(qmd)
    }

    fn dispatch(&mut self, qmd: &Descriptor) -> bool {
        if self.late {
            return true;
        }
        let Eye { memory, space, view, .. } = *self.eye;
        let read = |at: GPUVAddr, out: &mut [u8]| self.launches.read(self.eye, at, out);
        let places = view.launch_writes(memory, space, qmd, &read);
        self.done.places = self.done.places.take().zip(places).map(|(mut all, places)| {
            all.extend(places);
            all
        });
        true
    }

    fn release(&mut self, address: u64, payload: u32, flags: u32) -> bool {
        let size = if flags >> 30 == 0 { 16 } else { 4 };
        if !self.eye.memory.is_fully_mapped_range(address, size) {
            return false;
        }
        self.done.releases.push(Release { address, payload, flags });
        true
    }
}

/// The upload that a channel's compute class is in, until all of its words were sent.
#[derive(Default)]
pub(super) struct UploadKeeper(Option<Kept>);

struct Kept {
    at: GPUVAddr,
    size: u64,
    before: u64,
    /// The last write to its places, which is its own.
    last: u64,
    words: Vec<u32>,
}

impl UploadKeeper {
    /// One begins, of one line.
    pub fn begin(&mut self, eye: &Eye<'_>, at: GPUVAddr, size: u64) {
        self.0 = (1..=LARGEST_UPLOAD).contains(&size).then(|| {
            let before = eye.target(at, size);
            Kept { at, size, before, last: before, words: Vec::new() }
        });
    }

    /// Another kind begins.
    pub fn end(&mut self) {
        self.0 = None;
    }

    /// Words are about to be sent. Something else that wrote there, or that it goes elsewhere now, ends it.
    pub fn check(&mut self, eye: &Eye<'_>, at: GPUVAddr, size: u64) {
        if let Some(kept) = &self.0
            && (kept.at, kept.size, kept.last) != (at, size, eye.target(at, size))
        {
            self.0 = None;
        }
    }

    /// They were sent and noted.
    pub fn sent(&mut self, launches: &mut Launches, eye: &Eye<'_>, words: &[u32], is_last: bool) {
        let Some(kept) = &mut self.0 else { return };
        kept.last = eye.target(kept.at, kept.size);
        kept.words.extend_from_slice(words);
        if !is_last || (kept.words.len() as u64) * 4 < kept.size {
            return;
        }
        let Some(kept) = self.0.take() else { return };
        let mut bytes: Vec<u8> = kept.words.iter().flat_map(|word| word.to_le_bytes()).collect();
        bytes.truncate(kept.size as usize);
        if launches.uploads.len() == UPLOADS {
            launches.uploads.pop_front();
        }
        launches.uploads.push_back(Upload {
            space: eye.space,
            at: kept.at,
            bytes,
            position: kept.last,
            before: kept.before,
        });
    }
}

#[cfg(test)]
mod tests {
    use nx2_mem::PhysicalMemory;
    use nx2_types::GpuVa;

    use super::*;
    use crate::space::{Memory, Space};

    /// The card wrote the page at 0x3000.
    struct Caches;
    impl View for Caches {
        fn may_be_gpu_written(&self, addr: DAddr, _: u64) -> bool {
            addr >> 12 == 3
        }
        fn may_hold_images(&self, _: DAddr, _: u64) -> bool {
            false
        }
        fn may_hold_reports(&self, _: DAddr, _: u64) -> bool {
            false
        }
        /// The address in the constant buffer that word 32 names.
        fn launch_writes(
            &self,
            _: MemoryManager<'_>,
            _: u32,
            qmd: &Descriptor,
            read: &dyn Fn(GPUVAddr, &mut [u8]) -> bool,
        ) -> Option<Vec<(DAddr, u64)>> {
            let mut place = [0; 8];
            read(qmd[32].into(), &mut place).then(|| vec![(u64::from_le_bytes(place), 0x40)])
        }
    }

    const AT: GPUVAddr = 0x1_0000;

    fn qmd(constants: GPUVAddr, dependencies: u32) -> Descriptor {
        let mut words = [0; 64];
        (words[4], words[18], words[32]) = (dependencies << 14, 0x30, constants as u32);
        (words[12], words[13], words[14]) = (1, 1, 1);
        words
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn a_launch_is_read_as_the_back_will_find_it() {
        let memory = Memory::new(PhysicalMemory::new(0x1_0000));
        let mut space = Space::default();
        space.map(GpuVa(AT), 0, 0x8000, 6);
        let memory = MemoryManager { space: Some(&space), memory: &memory };
        let (first, constants) = (AT + 0x1000, AT + 0x2000);
        memory.write_block_unsafe(first, &bytes(&qmd(constants, 0)));
        memory.write_block_unsafe(constants, &0x5000_u64.to_le_bytes());
        let mut writes = Writes::default();
        let mut launches = Launches::default();
        macro_rules! eye {
            ($ran:expr) => {
                Eye { memory, space: 0, writes: &writes, view: &Caches, ran: $ran }
            };
        }
        let places = |res: SignalResult| match res {
            SignalResult::Valued(done) => done.places,
            _ => None,
        };
        assert!(matches!(launches.signal(&eye!(0), 1, first, 3, None), SignalResult::Lost));
        launches.take_over(NativeQmdScheduler::default());
        let done = launches.signal(&eye!(0), 2, first, 3, None);
        assert_eq!(places(done), Some(vec![(0x5000, 0x40)]));

        // Two uploads that the back did not do: the address, and half of it again.
        let mut kept = UploadKeeper::default();
        for (at, words, position) in [(constants, &[0x6000, 1][..], 7), (constants + 4, &[0], 9)] {
            let size = words.len() as u64 * 4;
            kept.begin(&eye!(0), at, size);
            kept.check(&eye!(0), at, size);
            writes.note(at - AT, size, position);
            kept.sent(&mut launches, &eye!(0), words, true);
        }
        let done = launches.signal(&eye!(0), 10, first, 3, None);
        assert_eq!(places(done), Some(vec![(0x6000, 0x40)]));
        // Behind both, memory has it, whatever it is.
        let done = launches.signal(&eye!(9), 11, first, 3, None);
        assert_eq!(places(done), Some(vec![(0x5000, 0x40)]));

        // A QMD in a list, to which an upload adds. It waits for another launch.
        let second = AT + 0x1100;
        writes.note(second - AT, 256, 12);
        launches.note_inline(memory, second - AT, qmd(0, 1), 12, &[]);
        kept.begin(&eye!(0), second + 32 * 4, 4);
        writes.note(second - AT + 32 * 4, 4, 13);
        kept.sent(&mut launches, &eye!(0), &[constants as u32], true);
        assert_eq!(places(launches.signal(&eye!(0), 14, second, 3, None)), Some(vec![]));
        assert_eq!(
            places(launches.signal(&eye!(0), 15, second, 7, None)),
            Some(vec![(0x6000, 0x40)])
        );
    }

    #[test]
    fn what_the_front_cannot_know_loses_the_table_and_unplaced_waits_retry_late() {
        let memory = Memory::new(PhysicalMemory::new(0x1_0000));
        let mut space = Space::default();
        space.map(GpuVa(AT), 0, 0x8000, 6);
        let memory = MemoryManager { space: Some(&space), memory: &memory };
        let mut writes = Writes::default();
        let mut launches = Launches::default();
        let launch = qmd(AT + 0x3000, 0);
        // The place of the constants was written by the card: only where it writes is not known.
        launches.take_over(NativeQmdScheduler::default());
        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 0 };
        let done = launches.signal(&eye, 1, AT + 0x1000, 3, Some(&launch));
        assert!(
            matches!(done, SignalResult::Valued(d) if d.places.is_none()) && launches.is_known()
        );
        // The QMD itself is on a GPU-written page: hard loss.
        assert!(
            matches!(launches.signal(&eye, 2, AT + 0x3000, 3, None), SignalResult::Lost)
                && !launches.is_known()
        );

        // A write to anywhere is still to be done: signal queues into `waiting` (table NOT lost!)
        // and values late once `ran` catches up.
        memory.write_block_unsafe(AT + 0x1000, &bytes(&qmd(AT + 0x2000, 0)));
        memory.write_block_unsafe(AT + 0x2000, &0x5000_u64.to_le_bytes());
        launches.take_over(NativeQmdScheduler::default());
        writes.note_anywhere(5);
        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 4 };
        assert!(matches!(launches.signal(&eye, 6, AT + 0x1000, 3, None), SignalResult::Waiting));
        assert!(launches.is_known() && !launches.is_current());
        // Once back runs past 5, next signal catches up the waiting signal cleanly!
        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 5 };
        assert!(matches!(launches.signal(&eye, 7, AT + 0x1000, 3, None), SignalResult::Valued(_)));
        assert!(launches.is_current());
    }

    #[test]
    fn an_upload_that_something_else_writes_to_is_not_kept() {
        let memory = Memory::new(PhysicalMemory::new(0x1_0000));
        let mut space = Space::default();
        space.map(GpuVa(AT), 0, 0x8000, 6);
        let memory = MemoryManager { space: Some(&space), memory: &memory };
        let mut writes = Writes::default();
        let (mut launches, mut kept) = (Launches::default(), UploadKeeper::default());
        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 0 };
        kept.begin(&eye, AT, 8);
        writes.note(0, 4, 3);
        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 0 };
        kept.check(&eye, AT, 8);
        kept.sent(&mut launches, &eye, &[1, 2], true);
        assert!(launches.uploads.is_empty());
    }

    #[test]
    fn an_upload_that_covers_the_read_stops_walking_prior_writes() {
        let mut space = Space::default();
        space.map(GpuVa(0x1000), 0x1000, 0x2000, 0);
        let memory = Memory::new(PhysicalMemory::new(0x4000));
        let memory = MemoryManager { space: Some(&space), memory: &memory };
        let mut writes = Writes::default();
        let mut launches = Launches::default();
        let mut keeper = UploadKeeper::default();
        let mut pos = 0u64;

        // Reuse the same slot more than CHAIN (8) times while back stays at ran = 0, and cross
        // a 256-byte granule boundary at 0x10fc..0x1104.
        for round in 1..=12u32 {
            pos += 1;
            let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 0 };
            keeper.begin(&eye, 0x10f8, 16);
            writes.note(0x10f8, 16, pos);
            let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 0 };
            keeper.sent(&mut launches, &eye, &[round, round + 1, round + 2, round + 3], true);
        }

        let eye = Eye { memory, space: 0, writes: &writes, view: &Caches, ran: 0 };
        let mut out = [0u8; 8];
        // Crosses the 256-byte boundary (0x10fc..0x1104) after 12 (> CHAIN) overwrites.
        assert!(launches.read(&eye, 0x10fc, &mut out));
        let lo = u32::from_le_bytes(out[0..4].try_into().unwrap());
        let hi = u32::from_le_bytes(out[4..8].try_into().unwrap());
        assert_eq!((lo, hi), (13, 14));
    }
}
