//! `video_core/native_lowering` (.h and.cpp) (upstream reference), delegating Ampere capture,
//! trap-guard verification, address mapping, and Ampere-to-Maxwell lowering 1:1 to
//! `nx2_shader_recompiler::frontend::ampere`.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

pub use nx2_shader_recompiler::frontend::ampere::{
    CaptureResult, Instruction, LoweredProgram, LoweringOptions, ProgramCaptureState,
    TessellationStage, append_native_address_map, has_native_address_map, lower_to_maxwell,
    native_program_address, native_program_key, verify_trap_guards,
};

use super::ProgramHeader;
use super::cityhash::city_hash64;
use super::shader_info::Stage;

/// Byte size of one native Ampere 128-bit instruction.
pub const INSTRUCTION_SIZE: usize = size_of::<Instruction>();

/// Decodes a native Ampere instruction from 16 little-endian bytes.
#[inline]
#[must_use]
pub fn instruction_from_bytes(bytes: &[u8; 16]) -> Instruction {
    Instruction::from_le_bytes(*bytes)
}

/// A native (Switch 2) program after capture and Ampere-to-Maxwell lowering. The shader cache
/// keeps it so the environments built for the program's pipelines don't lower it again.
#[derive(Clone, Debug, Default)]
pub struct LoweredNativeCode {
    pub native_program_key: u64,
    /// The 80-byte Maxwell SPH followed by lowered 64-bit Maxwell instructions (with 0u64
    /// scheduling words every 32 bytes), trailing 0u64 padding, and the native address map.
    pub code: Vec<u64>,
    pub trap_prefix: Vec<Instruction>,
    /// Bytes of the native program that were read, header included.
    pub source_size: usize,
    /// Constant buffer holding the texture handles if the program requires one, otherwise `!0`
    /// (the engine's register value is used).
    pub texture_bound: u32,
}

/// What the lowering of a native program takes besides its instructions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeLoweringInputs {
    pub geometry: bool,
    pub stage: Stage,
    /// Where the code is in guest memory. Only programs loading their own address read it (see
    /// `loads_program_counter`).
    pub native_code_address: u64,
}

/// Byte offsets of the trap instructions, whose guards the caller verifies before lowering.
#[must_use]
pub fn native_trap_offsets(native: &[Instruction]) -> Vec<u32> {
    native
        .iter()
        .enumerate()
        .filter(|(_, instruction)| instruction.bits(0, 12) == 0x95c)
        .map(|(index, _)| (index * INSTRUCTION_SIZE) as u32)
        .collect()
}

/// Whether the lowering puts the address of the code into it: geometry programs loading the
/// program counter.
#[must_use]
pub fn loads_program_counter(native: &[Instruction], geometry: bool) -> bool {
    geometry && native.iter().any(|instruction| instruction.bits(0, 12) == 0x34e)
}

/// Lowers captured native Ampere instructions to canonical Maxwell instructions via
/// `nx2_shader_recompiler::frontend::ampere::lower_to_maxwell` (upstream `LowerNativeProgram`).
#[must_use]
pub fn lower_native_program(
    native: &[Instruction],
    inputs: &NativeLoweringInputs,
) -> LoweredProgram {
    let verified_traps = native_trap_offsets(native);
    let tessellation_stage = match inputs.stage {
        Stage::TessellationControl => TessellationStage::Control,
        Stage::TessellationEval => TessellationStage::Evaluation,
        _ => TessellationStage::None,
    };
    lower_to_maxwell(
        native,
        LoweringOptions {
            geometry: inputs.geometry,
            tensor: true,
            native_code_address: inputs.native_code_address,
            verified_traps: &verified_traps,
            tessellation_stage,
        },
    )
}

/// Packs a lowered native program into the reference canonical Maxwell environment code layout
/// (`MakeLoweredNativeCode`, `native_lowering.cpp:39-64`): 80-byte SPH, 64-bit instructions with
/// 0u64 Maxwell scheduling words every 32 bytes, trailing 0u64, and the native address map.
#[must_use]
pub fn make_lowered_native_code(
    native: &[Instruction],
    sph: &ProgramHeader,
    header_size: u32,
    verified_traps: &[u32],
    lowered: &LoweredProgram,
) -> LoweredNativeCode {
    let trap_count = verified_traps.last().map_or(0, |last| *last as usize / INSTRUCTION_SIZE + 1);
    let mut lowered_code =
        Vec::with_capacity(10 + lowered.instructions.len() + lowered.instructions.len() / 3 + 16);
    // The upstream reference `Shader::ProgramHeader` is 80 bytes (20 u32 words = 10 u64 words).
    for pair in sph.raw[..20].chunks_exact(2) {
        lowered_code.push(u64::from(pair[1]) << 32 | u64::from(pair[0]));
    }
    for &instruction in &lowered.instructions {
        if (lowered_code.len() * size_of::<u64>()) % 32 == 0 {
            // Maxwell scheduling word, absent from native instructions.
            lowered_code.push(0);
        }
        lowered_code.push(instruction);
    }
    // Keep the original padding ABI, then retain the native address map as unreachable data.
    lowered_code.push(0);
    append_native_address_map(&mut lowered_code, &lowered.source_instruction_offsets);
    LoweredNativeCode {
        native_program_key: native_program_key(native),
        code: lowered_code,
        trap_prefix: native[..trap_count.min(native.len())].to_vec(),
        source_size: header_size as usize + lowered.source_size as usize,
        texture_bound: lowered.required_texture_buffer,
    }
}

/// The bytes of words, in the order that they have in memory.
#[must_use]
pub fn code_bytes(code: &[u64]) -> &[u8] {
    // SAFETY: any u64 is eight bytes that are all initialised, and a byte needs no alignment.
    unsafe { std::slice::from_raw_parts(code.as_ptr().cast(), size_of_val(code)) }
}

/// The shader hash of native code (pipeline cache keys), with a version tag that isolates this
/// experimental ABI.
#[must_use]
pub fn native_shader_hash(code: &[u64]) -> u64 {
    city_hash64(code_bytes(code)) ^ 0x4f55_4e43_4500_0002
}
