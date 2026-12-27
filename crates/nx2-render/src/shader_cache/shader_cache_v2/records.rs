//! `video_core/shader_cache_v2/records` (.h and.cpp) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use super::cache_format::hash64;
use super::payload_io::{PayloadReader, PayloadWriter};
use crate::shader_environment::ProgramHeader;
use crate::shader_environment::capture::{
    CaptureResult, INSTRUCTION_SIZE, Instruction, LoweredNativeCode, NativeLoweringInputs,
    ProgramCaptureState, loads_program_counter, lower_native_program, make_lowered_native_code,
    native_program_key, native_shader_hash, native_trap_offsets,
};
use crate::shader_environment::shader_info::{Stage, stage_from_index};

const PROGRAM_PAYLOAD_VERSION: u32 = 1;

/// Identifies this build's Ampere-to-Maxwell lowering ABI so older records are relowered cleanly.
#[must_use]
pub fn lowering_stamp() -> u64 {
    2
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ProgramSource {
    #[default]
    NativeGraphics = 0,
    NativeCompute = 1,
}

/// A native program as captured from guest memory, the inputs its lowering took that its bytes
/// don't hold, and what the lowering made of it.
#[derive(Clone, Debug)]
pub struct ProgramRecord {
    pub source: ProgramSource,
    /// Stage
    pub stage: u32,
    /// Bytes of the native header before the code (128, or 0 for compute)
    pub header_size: u32,
    /// The shader program header (zeros for compute)
    pub sph: ProgramHeader,
    pub native: Vec<Instruction>,

    pub geometry: bool,
    /// 0 for none, 1 for control, 2 for evaluation
    pub tessellation_stage: u32,
    pub verified_traps: Vec<u32>,
    /// Where the code was in guest memory, for programs that load their own address (else 0)
    pub native_code_address: u64,

    pub lowering_stamp: u64,
    /// The environment's code
    pub lowered_code: Vec<u64>,
    pub texture_bound: u32,
    pub source_size: u64,
    /// The shader hash of the lowered code, which pipeline keys hold
    pub unique_hash: u64,
}

/// What the key of a program's record covers (see program_key), without copying it
#[derive(Clone, Copy)]
pub struct ProgramKeyInputs<'a> {
    pub source: ProgramSource,
    pub stage: u32,
    pub header_size: u32,
    pub sph: &'a ProgramHeader,
    pub geometry: bool,
    pub tessellation_stage: u32,
    /// 0 unless the lowering puts it into the code
    pub native_code_address: u64,
    pub verified_traps: &'a [u32],
    pub native: &'a [Instruction],
}

/// The key inputs of a native program captured `header_size` bytes after the start of its header,
/// lowered with these inputs and traps (native_trap_offsets)
#[must_use]
pub fn make_program_key_inputs<'a>(
    stage: Stage,
    header_size: u32,
    sph: &'a ProgramHeader,
    native: &'a [Instruction],
    inputs: &NativeLoweringInputs,
    verified_traps: &'a [u32],
) -> ProgramKeyInputs<'a> {
    ProgramKeyInputs {
        source: if stage == Stage::Compute {
            ProgramSource::NativeCompute
        } else {
            ProgramSource::NativeGraphics
        },
        stage: stage as u32,
        header_size,
        sph,
        geometry: inputs.geometry,
        tessellation_stage: match inputs.stage {
            Stage::TessellationControl => 1,
            Stage::TessellationEval => 2,
            _ => 0,
        },
        native_code_address: if loads_program_counter(native, inputs.geometry) {
            inputs.native_code_address
        } else {
            0
        },
        verified_traps,
        native,
    }
}

/// The key inputs a record holds
#[must_use]
pub fn program_key_inputs_of(record: &ProgramRecord) -> ProgramKeyInputs<'_> {
    ProgramKeyInputs {
        source: record.source,
        stage: record.stage,
        header_size: record.header_size,
        sph: &record.sph,
        geometry: record.geometry,
        tessellation_stage: record.tessellation_stage,
        native_code_address: record.native_code_address,
        verified_traps: &record.verified_traps,
        native: &record.native,
    }
}

/// The record of a native program captured `header_size` bytes after the start of its header and
/// lowered with these inputs into `lowered`
#[must_use]
pub fn make_program_record(
    stage: Stage,
    header_size: u32,
    sph: &ProgramHeader,
    native: &[Instruction],
    inputs: &NativeLoweringInputs,
    lowered: &LoweredNativeCode,
) -> ProgramRecord {
    let verified_traps = native_trap_offsets(native);
    let key = make_program_key_inputs(stage, header_size, sph, native, inputs, &verified_traps);
    ProgramRecord {
        source: key.source,
        stage: key.stage,
        header_size,
        sph: *sph,
        native: native.to_vec(),
        geometry: key.geometry,
        tessellation_stage: key.tessellation_stage,
        native_code_address: key.native_code_address,
        verified_traps: verified_traps.clone(),
        lowering_stamp: lowering_stamp(),
        lowered_code: lowered.code.clone(),
        texture_bound: lowered.texture_bound,
        source_size: lowered.source_size as u64,
        unique_hash: native_shader_hash(&lowered.code),
    }
}

/// Lowers a recorded program again with this build's Ampere-to-Maxwell lowering, without guest
/// memory. Returns `None` if lowering fails.
#[must_use]
pub fn relower_program(record: &ProgramRecord) -> Option<LoweredNativeCode> {
    let stage = stage_from_index(record.stage as usize);
    let inputs = NativeLoweringInputs {
        geometry: record.geometry,
        stage,
        native_code_address: record.native_code_address,
    };
    let lowered = lower_native_program(&record.native, &inputs);
    if !lowered.is_ok() {
        return None;
    }
    let verified_traps = native_trap_offsets(&record.native);
    Some(make_lowered_native_code(
        &record.native,
        &record.sph,
        record.header_size,
        &verified_traps,
        &lowered,
    ))
}

/// The record of a program lowered again by this build (relower_program), with its stamp. None
/// for a record without native instructions or one that doesn't lower.
#[must_use]
pub fn relower_program_record(record: &ProgramRecord) -> Option<ProgramRecord> {
    if record.native.is_empty() {
        return None;
    }
    let mut relowered = record.clone();
    let mut capture = ProgramCaptureState::default();
    for index in 0..relowered.native.len() {
        match capture.observe(&relowered.native[index], index as u32) {
            CaptureResult::InvalidTarget => return None,
            CaptureResult::Complete => {
                relowered.native.truncate(index + 1);
                break;
            }
            CaptureResult::Continue => {}
        }
    }
    if relowered.native.len() != record.native.len() {
        relowered.verified_traps = native_trap_offsets(&relowered.native);
        if !loads_program_counter(&relowered.native, relowered.geometry) {
            relowered.native_code_address = 0;
        }
    }
    let lowered = relower_program(&relowered)?;
    relowered.lowering_stamp = lowering_stamp();
    relowered.texture_bound = lowered.texture_bound;
    relowered.source_size = lowered.source_size as u64;
    relowered.unique_hash = native_shader_hash(&lowered.code);
    relowered.lowered_code = lowered.code;
    Some(relowered)
}

/// The code a record holds, laid out as make_lowered_native_code lays out a lowering. Takes the
/// record's lowered code.
#[must_use]
pub fn take_program_code(record: &mut ProgramRecord) -> Arc<LoweredNativeCode> {
    let trap_count =
        record.verified_traps.last().map_or(0, |last| *last as usize / INSTRUCTION_SIZE + 1);
    Arc::new(LoweredNativeCode {
        native_program_key: native_program_key(&record.native),
        code: std::mem::take(&mut record.lowered_code),
        trap_prefix: record.native[..trap_count.min(record.native.len())].to_vec(),
        source_size: record.source_size as usize,
        texture_bound: record.texture_bound,
    })
}

/// The record key of a program: a hash of everything its lowering depends on except the build.
/// The address of the code is part of it only where the lowering puts it into the code.
///
/// C++ feeds the fields to a streaming hash; here they are laid out in one buffer first.
#[must_use]
pub fn program_key(inputs: &ProgramKeyInputs<'_>) -> u64 {
    let mut out = PayloadWriter::default();
    out.put(inputs.source as u8);
    out.put(inputs.stage);
    out.put(inputs.header_size);
    out.put_span(&inputs.sph.raw);
    out.put(u8::from(inputs.geometry));
    out.put(inputs.tessellation_stage);
    out.put(inputs.native_code_address);
    out.put(inputs.verified_traps.len() as u64);
    out.put_span(inputs.verified_traps);
    out.put(inputs.native.len() as u64);
    for instruction in inputs.native {
        out.put_span(&instruction.words);
    }
    hash64(&out.take(), 0)
}

#[must_use]
pub fn program_key_of(record: &ProgramRecord) -> u64 {
    program_key(&program_key_inputs_of(record))
}

#[must_use]
pub fn encode_program(record: &ProgramRecord) -> Vec<u8> {
    let mut out = PayloadWriter::default();
    out.put(PROGRAM_PAYLOAD_VERSION);
    out.put(record.source as u8);
    out.put(u8::from(record.geometry));
    out.put(0u16);
    out.put(record.stage);
    out.put(record.header_size);
    out.put(record.tessellation_stage);
    out.put(record.texture_bound);
    out.put(record.native.len() as u32);
    out.put(record.verified_traps.len() as u32);
    out.put(record.lowered_code.len() as u32);
    out.put(record.native_code_address);
    out.put(record.lowering_stamp);
    out.put(record.source_size);
    out.put(record.unique_hash);
    out.put_span(&record.sph.raw);
    for instruction in &record.native {
        out.put_span(&instruction.words);
    }
    out.put_span(&record.verified_traps);
    out.put_span(&record.lowered_code);
    out.take()
}

#[must_use]
pub fn decode_program(payload: &[u8]) -> Option<ProgramRecord> {
    let mut input = PayloadReader::new(payload);
    if input.get::<u32>()? != PROGRAM_PAYLOAD_VERSION {
        return None;
    }
    let source = match input.get::<u8>()? {
        0 => ProgramSource::NativeGraphics,
        1 => ProgramSource::NativeCompute,
        _ => return None,
    };
    let geometry = input.get::<u8>()? != 0;
    input.get::<u16>()?;
    let stage = input.get()?;
    let header_size: u32 = input.get()?;
    let tessellation_stage = input.get()?;
    let texture_bound = input.get()?;
    let native_count: u32 = input.get()?;
    let trap_count: u32 = input.get()?;
    let code_count: u32 = input.get()?;
    let native_code_address = input.get()?;
    let lowering_stamp = input.get()?;
    let source_size = input.get()?;
    let unique_hash = input.get()?;
    let raw = input.get_vector::<u32>(32)?;
    let native = input.get_vector::<u32>(u64::from(native_count) * 4)?;
    let native = native.as_chunks::<4>().0.iter().map(|words| Instruction { words: *words });
    let native = native.collect();
    let verified_traps = input.get_vector(u64::from(trap_count))?;
    let lowered_code = input.get_vector(u64::from(code_count))?;
    if !input.at_end() || header_size as usize > size_of::<ProgramHeader>() {
        return None;
    }
    Some(ProgramRecord {
        source,
        stage,
        header_size,
        sph: ProgramHeader { raw: raw.try_into().ok()? },
        native,
        geometry,
        tessellation_stage,
        verified_traps,
        native_code_address,
        lowering_stamp,
        lowered_code,
        texture_bound,
        source_size,
        unique_hash,
    })
}

/// The lowering stamp of an encoded program, without decoding the rest
#[must_use]
pub fn program_stamp(payload: &[u8]) -> Option<u64> {
    // Version, source, geometry, reserved, seven u32 fields, then the code address before it
    const STAMP_OFFSET: usize = 4 + 1 + 1 + 2 + 7 * 4 + 8;
    let version = u32::from_le_bytes(payload.get(..4)?.try_into().ok()?);
    let stamp = payload.get(STAMP_OFFSET..STAMP_OFFSET + 8)?.try_into().ok()?;
    (version == PROGRAM_PAYLOAD_VERSION).then(|| u64::from_le_bytes(stamp))
}

/// The graphics and compute pipelines a session used (key hashes), a Used record keyed by the session
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UsedRecord {
    /// Orders sessions: the Unix time it started, in nanoseconds
    pub session_time: u64,
    pub pipelines: Vec<u64>,
    pub compute_pipelines: Vec<u64>,
}

/// "COMPUTE1"
const USED_COMPUTE_TAIL_MAGIC: u64 = 0x434f_4d50_5554_4531;

#[must_use]
pub fn encode_used(record: &UsedRecord) -> Vec<u8> {
    let mut out = PayloadWriter::default();
    out.put(record.session_time);
    out.put(record.pipelines.len() as u64);
    out.put_span(&record.pipelines);
    if !record.compute_pipelines.is_empty() {
        out.put(USED_COMPUTE_TAIL_MAGIC);
        out.put(record.compute_pipelines.len() as u64);
        out.put_span(&record.compute_pipelines);
    }
    out.take()
}

#[must_use]
pub fn decode_used(payload: &[u8]) -> Option<UsedRecord> {
    let mut input = PayloadReader::new(payload);
    let session_time = input.get()?;
    let count = input.get()?;
    let pipelines = input.get_vector(count)?;
    let mut record = UsedRecord { session_time, pipelines, compute_pipelines: Vec::new() };
    if input.at_end() {
        return Some(record);
    }
    if input.get::<u64>()? != USED_COMPUTE_TAIL_MAGIC {
        return None;
    }
    let compute_count = input.get()?;
    record.compute_pipelines = input.get_vector(compute_count)?;
    input.at_end().then_some(record)
}

/// An older cache this log was started from (a Migrated record keyed by its name's hash)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MigratedRecord {
    /// File name
    pub source: String,
    pub source_size: u64,
    /// Nanoseconds since the Unix epoch
    pub source_mtime: i64,
    pub source_version: u32,
    pub graphics: u32,
    pub compute: u32,
    pub used: u32,
}

#[must_use]
pub fn encode_migrated(record: &MigratedRecord) -> Vec<u8> {
    let mut out = PayloadWriter::default();
    out.put(record.source_size);
    out.put(record.source_mtime);
    out.put(record.source_version);
    out.put(record.graphics);
    out.put(record.compute);
    out.put(record.used);
    out.put(record.source.len() as u64);
    out.put_span(record.source.as_bytes());
    out.take()
}

#[must_use]
pub fn decode_migrated(payload: &[u8]) -> Option<MigratedRecord> {
    let mut input = PayloadReader::new(payload);
    let source_size = input.get()?;
    let source_mtime = input.get()?;
    let source_version = input.get()?;
    let graphics = input.get()?;
    let compute = input.get()?;
    let used = input.get()?;
    let length = input.get()?;
    let name = input.get_vector::<u8>(length)?;
    if !input.at_end() {
        return None;
    }
    let source = String::from_utf8_lossy(&name).into_owned();
    Some(MigratedRecord {
        source,
        source_size,
        source_mtime,
        source_version,
        graphics,
        compute,
        used,
    })
}
