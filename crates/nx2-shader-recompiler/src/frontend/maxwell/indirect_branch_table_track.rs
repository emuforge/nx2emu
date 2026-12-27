//! Indirect branch (`BRX`/`JMX`) jump-table pattern tracker.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/indirect_branch_table_track.{h,cpp}`.

use crate::environment::Environment;
use crate::exception::throw_logic_error;
use crate::frontend::ir::Reg;
use crate::frontend::maxwell::decode::decode;
use crate::frontend::maxwell::location::Location;
use crate::frontend::maxwell::opcodes::Opcode;
use crate::frontend::maxwell::translate::load_constant_encoding::{LdcEncoding, LdcMode, LdcSize};
use crate::frontend::maxwell::translate::{bit, bits, sbits};

/// Decoded jump table metadata for a `BRX` or `JMX` instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct IndirectBranchTableInfo {
    pub cbuf_index: u32,
    pub cbuf_offset: u32,
    pub num_entries: u32,
    pub branch_offset: i32,
    pub branch_reg: Reg,
}

#[inline]
fn enc_dest_reg(raw: u64) -> Reg {
    Reg::from_u32(bits(raw, 0, 8) as u32)
}

#[inline]
fn enc_src_reg(raw: u64) -> Reg {
    Reg::from_u32(bits(raw, 8, 8) as u32)
}

#[inline]
fn enc_immediate(raw: u64) -> u64 {
    bits(raw, 20, 19)
}

#[inline]
fn enc_is_negative(raw: u64) -> bool {
    bit(raw, 56)
}

#[inline]
fn enc_brx_offset(raw: u64) -> i32 {
    sbits(raw, 20, 24) as i32
}

/// Where a backwards walk reads next. Exhausted once it reads location 8 and wraps.
struct WalkPosition {
    pos: Location,
    exhausted: bool,
}

fn track<E, F>(
    env: &mut E,
    block_begin: Location,
    walk: &mut WalkPosition,
    mut func: F,
) -> Option<u64>
where
    E: Environment + ?Sized,
    F: FnMut(u64, Opcode) -> bool,
{
    while !walk.exhausted && walk.pos >= block_begin {
        let insn = env.read_instruction(walk.pos.offset());
        let read = walk.pos;
        walk.pos.back_in_place();
        walk.exhausted = walk.pos > read;
        if func(insn, decode(insn)) {
            return Some(insn);
        }
    }
    None
}

fn track_ldc<E: Environment + ?Sized>(
    env: &mut E,
    block_begin: Location,
    pos: &mut WalkPosition,
    brx_reg: Reg,
) -> Option<u64> {
    track(env, block_begin, pos, |insn, opcode| {
        let ldc = LdcEncoding::new(insn);
        opcode == Opcode::LDC
            && ldc.dest_reg() == brx_reg
            && ldc.size() == LdcSize::B32
            && ldc.mode() == LdcMode::Default
    })
}

fn track_shl<E: Environment + ?Sized>(
    env: &mut E,
    block_begin: Location,
    pos: &mut WalkPosition,
    ldc_reg: Reg,
) -> Option<u64> {
    track(env, block_begin, pos, |insn, opcode| {
        opcode == Opcode::SHL_imm && enc_dest_reg(insn) == ldc_reg
    })
}

fn track_imnmx<E: Environment + ?Sized>(
    env: &mut E,
    block_begin: Location,
    pos: &mut WalkPosition,
    shl_reg: Reg,
) -> Option<u64> {
    track(env, block_begin, pos, |insn, opcode| {
        opcode == Opcode::IMNMX_imm && enc_dest_reg(insn) == shl_reg
    })
}

/// Walks backward from a `BRX` or `JMX` instruction to locate its constant-buffer jump table.
pub fn track_indirect_branch_table<E: Environment + ?Sized>(
    env: &mut E,
    brx_pos: Location,
    block_begin: Location,
) -> Option<IndirectBranchTableInfo> {
    let brx_insn = env.read_instruction(brx_pos.offset());
    let brx_opcode = decode(brx_insn);
    if brx_opcode != Opcode::BRX && brx_opcode != Opcode::JMX {
        throw_logic_error("Tracked instruction is not BRX or JMX");
    }
    let brx_reg = enc_src_reg(brx_insn);
    let brx_offset = enc_brx_offset(brx_insn);

    let mut pos = WalkPosition { pos: brx_pos, exhausted: false };
    let ldc_insn = track_ldc(env, block_begin, &mut pos, brx_reg)?;
    let ldc = LdcEncoding::new(ldc_insn);
    let cbuf_index = ldc.index() as u32;
    let cbuf_offset = (ldc.offset() as i32) as u32;
    let ldc_reg = ldc.src_reg();

    let shl_insn = track_shl(env, block_begin, &mut pos, ldc_reg)?;
    let shl_reg = enc_src_reg(shl_insn);

    let imnmx_insn = track_imnmx(env, block_begin, &mut pos, shl_reg)?;
    if enc_is_negative(imnmx_insn) {
        return None;
    }
    let imnmx_immediate = enc_immediate(imnmx_insn) as u32;
    Some(IndirectBranchTableInfo {
        cbuf_index,
        cbuf_offset,
        num_entries: imnmx_immediate + 1,
        branch_offset: brx_offset,
        branch_reg: brx_reg,
    })
}
