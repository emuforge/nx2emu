//! Hashing and binary override serialization for lowered native Ampere programs.

use super::instruction::Instruction;
use super::lower_to_maxwell::LoweredProgram;

const HEADER_WORDS: usize = 6;
const HEADER_BYTES: usize = HEADER_WORDS * 4;
const MAGIC: u32 = 0x4e45_4445;
const VERSION_UNMAPPED: u32 = 0x3130_564f;
const VERSION_MAPPED: u32 = 0x3230_564f;

/// Computes the 64-bit FNV-1a key of a slice of native Ampere instructions.
pub fn native_program_key(source: &[Instruction]) -> u64 {
    let mut hash: u64 = 14_695_981_039_346_656_037;
    for instruction in source {
        for word in instruction.words {
            for byte in 0..4u32 {
                hash =
                    (hash ^ u64::from((word >> (byte * 8)) & 255)).wrapping_mul(1_099_511_628_211);
            }
        }
    }
    hash
}

/// Encodes a lowered program together with its exact source instructions into a binary override blob.
///
/// The private iteration format stores version, lengths, texture bank, exact original
/// instructions, then the newly generated canonical instructions and address map offsets.
/// Source bytes are compared directly; the filename hash is only an index.
pub fn encode_program_override(source: &[Instruction], program: &LoweredProgram) -> Vec<u8> {
    let source_bytes = std::mem::size_of_val(source);
    if !program.is_ok()
        || program.source_size as usize != source_bytes
        || program.source_instruction_offsets.len() != source.len()
    {
        return Vec::new();
    }
    let header: [u32; HEADER_WORDS] = [
        MAGIC,
        VERSION_MAPPED,
        source_bytes as u32,
        program.instructions.len() as u32,
        program.required_texture_buffer,
        program.source_instruction_offsets.len() as u32,
    ];
    let total = HEADER_BYTES
        + source_bytes
        + program.instructions.len() * 8
        + program.source_instruction_offsets.len() * 4;
    let mut bytes = Vec::with_capacity(total);
    for word in header {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    for instruction in source {
        bytes.extend_from_slice(&instruction.to_le_bytes());
    }
    for &instruction in &program.instructions {
        bytes.extend_from_slice(&instruction.to_le_bytes());
    }
    for &offset in &program.source_instruction_offsets {
        bytes.extend_from_slice(&offset.to_le_bytes());
    }
    bytes
}

fn read_header(bytes: &[u8]) -> Option<[u32; HEADER_WORDS]> {
    if bytes.len() < HEADER_BYTES {
        return None;
    }
    let mut header = [0u32; HEADER_WORDS];
    for (i, slot) in header.iter_mut().enumerate() {
        let start = i * 4;
        *slot = u32::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
        ]);
    }
    Some(header)
}

/// Validates an override blob header and total length, returning the original source size in bytes.
///
/// Returns `0` if the blob is malformed.
pub fn program_override_source_size(bytes: &[u8]) -> u32 {
    let Some(header) = read_header(bytes) else {
        return 0;
    };
    let mapped = header[1] == VERSION_MAPPED;
    let insn_size = std::mem::size_of::<Instruction>() as u32;
    if header[0] != MAGIC
        || (!mapped && header[1] != VERSION_UNMAPPED)
        || (if mapped { header[5] != header[2] / 16 } else { header[5] != 0 })
        || header[2] == 0
        || header[2] % insn_size != 0
        || header[2] > 1_048_576
        || header[3] == 0
        || header[3] > 1_048_576
        || (header[4] != u32::MAX && header[4] >= 18)
    {
        return 0;
    }
    let expected =
        HEADER_BYTES + (header[2] as usize) + (header[3] as usize) * 8 + (header[5] as usize) * 4;
    if bytes.len() != expected {
        return 0;
    }
    header[2]
}

/// Decodes and verifies a binary override blob against the expected `source` instructions.
pub fn decode_program_override(bytes: &[u8], source: &[Instruction]) -> LoweredProgram {
    let fail = |message: &'static str| -> LoweredProgram {
        LoweredProgram { error: message, ..LoweredProgram::default() }
    };
    if program_override_source_size(bytes) == 0 {
        return fail("invalid native override header or length");
    }
    let header = read_header(bytes).unwrap();
    let source_bytes = std::mem::size_of_val(source);
    if header[2] as usize != source_bytes {
        return fail("native override source length mismatch");
    }
    let payload_source = &bytes[HEADER_BYTES..HEADER_BYTES + source_bytes];
    for (i, instruction) in source.iter().enumerate() {
        let start = i * 16;
        if payload_source[start..start + 16] != instruction.to_le_bytes() {
            return fail("native override source mismatch");
        }
    }
    let insn_count = header[3] as usize;
    let insn_start = HEADER_BYTES + source_bytes;
    let mut instructions = Vec::with_capacity(insn_count);
    for i in 0..insn_count {
        let start = insn_start + i * 8;
        instructions.push(u64::from_le_bytes([
            bytes[start],
            bytes[start + 1],
            bytes[start + 2],
            bytes[start + 3],
            bytes[start + 4],
            bytes[start + 5],
            bytes[start + 6],
            bytes[start + 7],
        ]));
    }
    let mut source_instruction_offsets = Vec::new();
    if header[5] != 0 {
        let map_count = header[5] as usize;
        let map_start = insn_start + insn_count * 8;
        source_instruction_offsets.reserve(map_count);
        let mut previous = 0u32;
        for i in 0..map_count {
            let start = map_start + i * 4;
            let offset = u32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ]);
            if offset as usize >= instructions.len() || offset < previous {
                return fail("native override address map mismatch");
            }
            previous = offset;
            source_instruction_offsets.push(offset);
        }
    }
    LoweredProgram {
        instructions,
        source_instruction_offsets,
        source_size: header[2],
        required_texture_buffer: header[4],
        high_uniform_registers: 0,
        error_offset: 0,
        error: "",
    }
}
