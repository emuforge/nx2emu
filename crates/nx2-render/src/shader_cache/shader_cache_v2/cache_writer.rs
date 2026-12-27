//! `video_core/shader_cache_v2/cache_writer` (.h and.cpp) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::cache_file::{CompactLimit, WriteResult, append_to_log, compact_log};
use super::cache_format::{RecordKind, encode_record};
use crate::shader_environment::log::{log_error, log_warning};

#[derive(Clone, Copy, Debug)]
pub struct WriterOptions {
    /// Queued records are written once none has been added for this long...
    pub idle: Duration,
    /// ...or once the first of them has waited this long
    pub interval: Duration,
    /// How long one write tries for the log's lock before its records wait for the next try
    pub lock_wait: Duration,
    /// Between tries while another process holds the lock or a write fails
    pub retry: Duration,
}

impl Default for WriterOptions {
    fn default() -> Self {
        Self {
            idle: Duration::from_millis(250),
            interval: Duration::from_millis(2000),
            lock_wait: Duration::from_millis(50),
            retry: Duration::from_millis(250),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WriterStats {
    pub written_records: u64,
    pub written_bytes: u64,
    /// Writes put off because another process held the lock
    pub busy: u64,
    /// Writes that failed and wait to be tried again
    pub failed: u64,
    /// Records never written: the file is another format version's
    pub dropped: u64,
    pub compactions: u64,
}

/// A record the writer put in the file
#[derive(Clone, Copy, Debug)]
pub struct WrittenRecord {
    pub kind: RecordKind,
    pub key: u64,
    /// Where it begins in the file
    pub offset: u64,
}

/// Called on the writer thread with the records of each write once they are in the file, in the
/// order they were appended
pub type OnWritten = Box<dyn Fn(&[WrittenRecord]) + Send + Sync>;

#[derive(Default)]
struct State {
    queued: Vec<u8>,
    /// With on_written: the queued records, their offsets taken from the start of `queued`
    queued_index: Vec<WrittenRecord>,
    queued_records: u64,
    first_queued: Option<Instant>,
    last_queued: Option<Instant>,
    retry_at: Option<Instant>,
    events: u64,
    draining: u32,
    writing: bool,
    /// A compaction asked for
    compact: Option<CompactLimit>,
    stats: WriterStats,
    stop: bool,
}

struct Shared {
    file: PathBuf,
    options: WriterOptions,
    on_written: Option<OnWritten>,
    mutex: Mutex<State>,
    work_cv: Condvar,
    drained_cv: Condvar,
}

/// The one thread that writes a log. Any thread queues records; they are written in order,
/// holding the log's lock (see append_to_log). While another process holds it, or a write fails,
/// the records stay queued and are tried again: a record is never left out for that.
pub struct CacheWriter {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl CacheWriter {
    /// How long destruction waits for queued records to be written
    pub const SHUTDOWN_DRAIN: Duration = Duration::from_millis(3000);

    #[must_use]
    pub fn new(file: PathBuf, options: WriterOptions, on_written: Option<OnWritten>) -> Self {
        let shared = Arc::new(Shared {
            file,
            options,
            on_written,
            mutex: Mutex::default(),
            work_cv: Condvar::new(),
            drained_cv: Condvar::new(),
        });
        let writer = shared.clone();
        let builder = std::thread::Builder::new().name("ShaderCacheWriter".into());
        let thread = builder.spawn(move || writer.run()).expect("the shader cache writer");
        Self { shared, thread: Some(thread) }
    }

    pub fn append(&self, kind: RecordKind, key: u64, payload: &[u8]) {
        let mut record = Vec::new();
        encode_record(&mut record, kind, key, payload, 0);
        let mut state = self.shared.lock();
        let now = Instant::now();
        if state.queued_records == 0 {
            state.first_queued = Some(now);
        }
        state.last_queued = Some(now);
        if self.shared.on_written.is_some() {
            let offset = state.queued.len() as u64;
            state.queued_index.push(WrittenRecord { kind, key, offset });
        }
        state.queued.extend(record);
        state.queued_records += 1;
        state.events += 1;
        self.shared.work_cv.notify_one();
    }

    /// Compacts the log (compact_log) once the records queued now are written. It is left for a
    /// later boot while another process holds the lock.
    pub fn compact(&self, limit: CompactLimit) {
        let mut state = self.shared.lock();
        state.compact = Some(limit);
        state.events += 1;
        self.shared.work_cv.notify_one();
    }

    /// Writes the queued records now, and a compaction asked for. True when none is left, false
    /// when `deadline` passed first.
    pub fn drain(&self, deadline: Duration) -> bool {
        let mut state = self.shared.lock();
        state.draining += 1;
        state.events += 1;
        self.shared.work_cv.notify_one();
        let left = |state: &mut State| {
            state.queued_records != 0 || state.writing || state.compact.is_some()
        };
        let waited = self.shared.drained_cv.wait_timeout_while(state, deadline, left);
        let (mut state, _) = waited.expect("the cache writer");
        state.draining -= 1;
        !left(&mut state)
    }

    #[must_use]
    pub fn stats(&self) -> WriterStats {
        self.shared.lock().stats
    }

    #[must_use]
    pub fn file(&self) -> &Path {
        &self.shared.file
    }
}

impl Drop for CacheWriter {
    fn drop(&mut self) {
        let drained = self.drain(Self::SHUTDOWN_DRAIN);
        {
            let mut state = self.shared.lock();
            if !drained {
                log_warning!(
                    "{} shader cache records were not written to {}",
                    state.queued_records,
                    self.shared.file.display()
                );
            }
            state.stop = true;
        }
        self.shared.work_cv.notify_all();
        if let Some(thread) = self.thread.take() {
            // A panic of the writer has been printed by then.
            let _ = thread.join();
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.mutex.lock().expect("the cache writer")
    }

    fn run(&self) {
        let mut state = self.lock();
        while !state.stop {
            let now = Instant::now();
            let seen = state.events;
            if state.queued_records != 0 {
                let first = state.first_queued.unwrap_or(now) + self.options.interval;
                let last = state.last_queued.unwrap_or(now) + self.options.idle;
                let due = if state.draining != 0 { now } else { last.min(first) };
                let due = state.retry_at.map_or(due, |retry_at| retry_at.max(due));
                if now >= due {
                    state = self.write_queued(state);
                    continue;
                }
                let waited = self.work_cv.wait_timeout_while(state, due - now, |state| {
                    state.events == seen && !state.stop
                });
                state = waited.expect("the cache writer").0;
                continue;
            }
            if let Some(limit) = state.compact.take() {
                state.writing = true;
                drop(state);
                let result = compact_log(&self.file, &limit);
                state = self.lock();
                state.writing = false;
                if result == WriteResult::Written {
                    state.stats.compactions += 1;
                }
                self.drained_cv.notify_all();
                continue;
            }
            let waited =
                self.work_cv.wait_while(state, |state| state.events == seen && !state.stop);
            state = waited.expect("the cache writer");
        }
    }

    fn write_queued<'a>(&'a self, mut state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        let mut batch = std::mem::take(&mut state.queued);
        let mut batch_index = std::mem::take(&mut state.queued_index);
        let count = std::mem::take(&mut state.queued_records);
        let first = state.first_queued;
        state.writing = true;
        drop(state);

        let mut batch_offset = 0;
        let give_up = Instant::now() + self.options.lock_wait;
        let result = loop {
            let result = append_to_log(&self.file, &batch, Some(&mut batch_offset));
            if result != WriteResult::Busy || Instant::now() >= give_up {
                break result;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        if let (WriteResult::Written, Some(on_written)) = (result, &self.on_written) {
            // Without the lock: the callback may take its owner's lock, which is held around append.
            for record in &mut batch_index {
                record.offset += batch_offset;
            }
            on_written(&batch_index);
        }

        let mut state = self.lock();
        state.writing = false;
        match result {
            WriteResult::Written => {
                state.stats.written_records += count;
                state.stats.written_bytes += batch.len() as u64;
            }
            WriteResult::Busy | WriteResult::Failed | WriteResult::Exists => {
                // Ahead of the records queued meanwhile, so that later records stay later
                if result == WriteResult::Busy {
                    state.stats.busy += 1;
                } else {
                    state.stats.failed += 1;
                }
                let size = batch.len() as u64;
                batch_index.extend(
                    state
                        .queued_index
                        .iter()
                        .map(|record| WrittenRecord { offset: record.offset + size, ..*record }),
                );
                state.queued_index = batch_index;
                batch.append(&mut state.queued);
                state.queued = batch;
                state.queued_records += count;
                state.first_queued = first;
                state.retry_at = Some(Instant::now() + self.options.retry);
            }
            WriteResult::OtherVersion => {
                if state.stats.dropped == 0 {
                    log_error!(
                        "Not writing to shader cache {}: another format version made it",
                        self.file.display()
                    );
                }
                state.stats.dropped += count;
            }
        }
        self.drained_cv.notify_all();
        state
    }
}
