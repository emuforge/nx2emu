//! `video_core/shader_cache_v2/cache` (.h and.cpp) (upstream reference). The counts for its stutter trace, a developer tool, are
//! left out (cache.cpp:149-152).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::cache_format::{LogRecord, RecordKind};
use super::cache_writer::{CacheWriter, WriterOptions};
use super::records::{
    ProgramKeyInputs, ProgramRecord, decode_program, encode_program, lowering_stamp, program_key,
    program_key_of, program_stamp, take_program_code,
};
use crate::shader_environment::capture::LoweredNativeCode;
use crate::shader_environment::log::log_info;

/// The log of a title, in its shader cache directory (v3 uses the upstream reference 1:1 lowered Maxwell + SPIR-V).
pub const FILE_NAME: &str = "nx2-cache.v3.bin";
/// What the driver compiled for that title's pipelines, beside it (driver_blobs)
pub const DRIVER_FILE_NAME: &str = "nx2-cache.v3.driver.bin";

/// What the log held for a program the shader cache captured
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProgramLookup {
    /// A record of this build's lowering: its code is used without lowering
    Hit,
    /// No record of it
    #[default]
    Miss,
    /// A record of another build's lowering
    Stale,
}

#[derive(Clone, Default)]
pub struct FoundProgram {
    pub lookup: ProgramLookup,
    /// On a hit
    pub code: Option<Arc<LoweredNativeCode>>,
}

/// A record of this build's lowering, its code moved out into `code`
struct LoadedProgram {
    record: ProgramRecord,
    code: Arc<LoweredNativeCode>,
}

#[derive(Default)]
struct ProgramCounts {
    lookups: AtomicU64,
    lookup_ns: AtomicU64,
    lowering_ns: AtomicU64,
}

#[derive(Default)]
struct Programs {
    /// Record key -> lowering stamp
    stamps: HashMap<u64, u64>,
    keep_stale: bool,
}

/// A title's v2 log: the thread writing it, and the programs it holds.
pub struct Cache {
    programs: Mutex<Programs>,
    /// Set once by load_programs, then never changed (`loaded` and `loaded_ready` of C++)
    loaded: OnceLock<HashMap<u64, LoadedProgram>>,
    counts: [ProgramCounts; 3],
    writer: CacheWriter,
}

/// Whether a record holds these inputs: a key that matches by chance never gives another
/// program's code
fn holds_inputs(record: &ProgramRecord, inputs: &ProgramKeyInputs<'_>) -> bool {
    record.source == inputs.source
        && record.stage == inputs.stage
        && record.header_size == inputs.header_size
        && record.geometry == inputs.geometry
        && record.tessellation_stage == inputs.tessellation_stage
        && record.native_code_address == inputs.native_code_address
        && record.sph == *inputs.sph
        && record.verified_traps == inputs.verified_traps
        && record.native == inputs.native
}

impl Cache {
    #[must_use]
    pub fn new(file: PathBuf, options: WriterOptions) -> Self {
        Self {
            programs: Mutex::default(),
            loaded: OnceLock::new(),
            counts: Default::default(),
            writer: CacheWriter::new(file, options, None),
        }
    }

    #[must_use]
    pub fn writer(&self) -> &CacheWriter {
        &self.writer
    }

    /// Notes a Program record the log holds (see program_stamp), so that it isn't written again
    pub fn add_program(&self, key: u64, lowering_stamp: u64) {
        self.programs.lock().expect("the programs").stamps.insert(key, lowering_stamp);
    }

    /// Takes the Program records of the log read at boot: the ones of this build's lowering are
    /// looked up from then on (find_program), and all are noted (add_program). Called once, while
    /// find_program may already run on another thread.
    pub fn load_programs(&self, live: &[LogRecord<'_>]) {
        let mut table = HashMap::new();
        for entry in live {
            if entry.kind != RecordKind::Program {
                continue;
            }
            let Some(stamp) = program_stamp(entry.payload) else {
                continue;
            };
            self.add_program(entry.key, stamp);
            if stamp != lowering_stamp() {
                continue;
            }
            // A record under another key than its inputs make would never be found
            let Some(mut record) =
                decode_program(entry.payload).filter(|record| program_key_of(record) == entry.key)
            else {
                continue;
            };
            let code = take_program_code(&mut record);
            table.insert(entry.key, LoadedProgram { record, code });
        }
        assert!(self.loaded.set(table).is_ok(), "the programs are loaded once");
    }

    /// The record of the program these inputs describe, if load_programs took one of this build's
    /// lowering. Without locks on a hit; safe beside the writer thread.
    #[must_use]
    pub fn find_program(&self, inputs: &ProgramKeyInputs<'_>) -> FoundProgram {
        let key = program_key(inputs);
        if let Some(program) = self.loaded.get().and_then(|loaded| loaded.get(&key))
            && holds_inputs(&program.record, inputs)
        {
            return FoundProgram { lookup: ProgramLookup::Hit, code: Some(program.code.clone()) };
        }
        let programs = self.programs.lock().expect("the programs");
        let stale = programs.stamps.get(&key).is_some_and(|stamp| *stamp != lowering_stamp());
        let lookup = if stale { ProgramLookup::Stale } else { ProgramLookup::Miss };
        FoundProgram { lookup, code: None }
    }

    /// Counts a lookup (find_program) for the summary logged on destruction: the time to capture
    /// and look the program up, and to lower it after a hit was missed.
    pub fn count_program(&self, lookup: ProgramLookup, lookup_ns: u64, lowering_ns: u64) {
        let count = &self.counts[lookup as usize];
        count.lookups.fetch_add(1, Ordering::Relaxed);
        count.lookup_ns.fetch_add(lookup_ns, Ordering::Relaxed);
        count.lowering_ns.fetch_add(lowering_ns, Ordering::Relaxed);
    }

    /// Queues the record of a program unless the log holds it from this build's lowering, or
    /// from another build's after keep_stale_programs
    pub fn record_program(&self, record: &ProgramRecord) {
        let key = program_key_of(record);
        {
            let mut programs = self.programs.lock().expect("the programs");
            let keep_stale = programs.keep_stale;
            if let Some(stamp) = programs.stamps.get(&key)
                && (*stamp == record.lowering_stamp || keep_stale)
            {
                return;
            }
            programs.stamps.insert(key, record.lowering_stamp);
        }
        self.writer.append(RecordKind::Program, key, &encode_program(record));
    }

    /// Leaves the records of another build's lowering in place for this session, when the boot
    /// load didn't lower them again: the pipeline records built from them move to this build's
    /// code only when a later boot load does
    pub fn keep_stale_programs(&self) {
        self.programs.lock().expect("the programs").keep_stale = true;
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        let load = |lookup: ProgramLookup, field: fn(&ProgramCounts) -> &AtomicU64| {
            field(&self.counts[lookup as usize]).load(Ordering::Relaxed)
        };
        let us_each = |ns: u64, lookups: u64| {
            if lookups == 0 { 0.0 } else { ns as f64 / 1000.0 / lookups as f64 }
        };
        let hits = load(ProgramLookup::Hit, |counts| &counts.lookups);
        let misses = load(ProgramLookup::Miss, |counts| &counts.lookups);
        let stale = load(ProgramLookup::Stale, |counts| &counts.lookups);
        let lowered = misses + stale;
        if hits + lowered == 0 {
            return;
        }
        let lowered_lookup_ns = load(ProgramLookup::Miss, |counts| &counts.lookup_ns)
            + load(ProgramLookup::Stale, |counts| &counts.lookup_ns);
        let lowering_ns = load(ProgramLookup::Miss, |counts| &counts.lowering_ns)
            + load(ProgramLookup::Stale, |counts| &counts.lowering_ns);
        log_info!(
            "Shader cache v2 programs: {hits} from records ({:.1} us each to capture and look up), \
             {lowered} lowered ({misses} without a record, {stale} with a stale one; {:.1} us each \
             to capture and look up, then {:.1} us to lower)",
            us_each(load(ProgramLookup::Hit, |counts| &counts.lookup_ns), hits),
            us_each(lowered_lookup_ns, lowered),
            us_each(lowering_ns, lowered)
        );
    }
}
