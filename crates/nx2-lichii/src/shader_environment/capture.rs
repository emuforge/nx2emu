//! How a program of the console is found in memory and checked before it is translated: `video_core/native_lowering`,
//! `shader_recompiler/frontend/ampere/{instruction.h, program_capture.h, trap_guards.h}` and `NativeProgramKey` of
//! `program_override.h`.
//!
//! Lichii lowers a captured program to Maxwell code here. nx2-shader reads the console's instructions itself, so the
//! environment keeps them as they are, and `LoweredNativeCode::code` is the program's header and its instructions.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use super::cityhash::city_hash64;
use super::shader_info::Stage;

/// `Shader::Ampere::Instruction`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Instruction {
    pub words: [u32; 4],
}

impl Instruction {
    pub const SIZE: usize = 16;

    #[must_use]
    pub fn bits(&self, offset: u32, count: u32) -> u32 {
        let word = (offset / 32) as usize;
        let mut bits = u64::from(self.words[word]);
        if word + 1 < self.words.len() {
            bits |= u64::from(self.words[word + 1]) << 32;
        }
        (bits >> (offset % 32) & ((1 << count) - 1)) as u32
    }

    #[must_use]
    pub fn from_bytes(bytes: &[u8; 16]) -> Self {
        let words = bytes.as_chunks::<4>().0;
        Self { words: std::array::from_fn(|index| u32::from_le_bytes(words[index])) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureResult {
    Continue,
    Complete,
    InvalidTarget,
}

/// `Shader::Ampere::ProgramCaptureState`: finds the end of a program while its instructions are read.
#[derive(Default)]
pub struct ProgramCaptureState {
    exit_setup: [Instruction; 5],
    last_call_target: u32,
    last_forward_target: u32,
    main_exited: bool,
    computed_branch: bool,
    exit_seen: bool,
    predicated_exit_seen: bool,
    previous_unconditional_backward_branch: bool,
}

impl ProgramCaptureState {
    pub const MAXIMUM_INSTRUCTIONS: u32 = 65536;

    pub fn observe(&mut self, instruction: &Instruction, index: u32) -> CaptureResult {
        const MAXIMUM: u32 = ProgramCaptureState::MAXIMUM_INSTRUCTIONS;
        let opcode = instruction.bits(0, 12);
        let unconditional = instruction.bits(12, 4) == 7;
        let after_unconditional_backward_branch = self.previous_unconditional_backward_branch;
        self.previous_unconditional_backward_branch = false;
        let setup_size = self.exit_setup.len() as u32;
        if index < setup_size {
            self.exit_setup[index as usize] = *instruction;
            let setup = &self.exit_setup;
            if index + 1 == setup_size
                && setup.iter().all(|setup| setup.words[3] & 0xc000_01ff == 0)
                && setup[0].words[0] == 0x0000_734e
                && setup[0].words[1] == 0
                && setup[0].words[2] == 0
                && setup[1].words[0] == 0x0003_7802
                && setup[1].words[2] == 0xf00
                && setup[2].words[0] == 0x0000_7210
                && setup[2].words[1] == 3
                && setup[2].words[2] == 0x07f1_e0ff
                && setup[3].words[1] == 0xff
                && ((setup[3].words[0] == 0x0101_7210 && setup[3].words[2] == 0x007f_e4ff)
                    || (setup[3].words[0] == 0xff01_7224 && setup[3].words[2] == 0x000e_0401))
                && instruction.words[0] == 0x0000_7357
                && instruction.words[1] == 0
                && instruction.words[2] == 0
            {
                let target = setup[1].words[1];
                if target < setup_size * 16 || target % 16 != 0 || target >= MAXIMUM * 16 {
                    return CaptureResult::InvalidTarget;
                }
                self.last_forward_target = self.last_forward_target.max(target / 16);
            }
        }
        if opcode == 0x944 || opcode == 0x947 || opcode == 0x945 {
            // BRA keeps its .DIV/.CONV mode in the offset's two low bits.
            let low = instruction.words[1] & if opcode == 0x947 { !3 } else { !0 };
            let raw = u64::from(low) | u64::from(instruction.words[2] & 0x3ffff) << 32;
            let relative = if opcode == 0x945 {
                i64::from(instruction.words[1] as i32)
            } else {
                (raw << 14) as i64 >> 14
            };
            let here = i64::from(index) * 16;
            let target = here + 16 + relative;
            if target < 0 || target % 16 != 0 || target >= i64::from(MAXIMUM) * 16 {
                return CaptureResult::InvalidTarget;
            }
            let diverged_only = opcode == 0x947 && instruction.bits(32, 2) == 2;
            // CALL.REL.NOINC (bit 86) pushes no return address, but its callee still returns
            // with RET.REL.NODEC through the link register set ahead of the call. A predicated one
            // is a loop-exit jump inside the program, as the lowering treats it: counted as a call,
            // its target would hold the main EXIT back and the capture would run on past the
            // shader.
            let noinc_jump = opcode == 0x944
                && instruction.words[2] & 0x40_0000 != 0
                && instruction.bits(12, 4) != 7;
            let prior_forward_target = self.last_forward_target;
            let target_index = (target / 16) as u32;
            if opcode == 0x944 && !noinc_jump {
                self.last_call_target = self.last_call_target.max(target_index);
            } else if !diverged_only {
                self.last_forward_target = self.last_forward_target.max(target_index);
            }
            let unreachable_after_predicated_exit = self.predicated_exit_seen
                && after_unconditional_backward_branch
                && prior_forward_target < index;
            let always = opcode == 0x947
                && unconditional
                && !diverged_only
                && instruction.bits(87, 4) == 7;
            if always
                && target == here
                && (self.computed_branch
                    || ((self.exit_seen || unreachable_after_predicated_exit)
                        && index >= self.last_forward_target
                        && index >= self.last_call_target))
            {
                return CaptureResult::Complete;
            }
            if always && target < here {
                self.previous_unconditional_backward_branch = true;
            }
        }
        let any_exit = opcode == 0x94d && instruction.bits(84, 2) == 0;
        let unconditional_exit = any_exit && unconditional && instruction.bits(87, 4) == 7;
        self.exit_seen |= unconditional_exit;
        self.predicated_exit_seen |= any_exit && !unconditional_exit;
        if opcode == 0x949 || opcode == 0x958 {
            self.computed_branch = true;
        }
        if self.computed_branch {
            return CaptureResult::Continue;
        }
        if unconditional_exit && index >= self.last_forward_target {
            if index >= self.last_call_target {
                return CaptureResult::Complete;
            }
            self.main_exited = true;
        }
        if opcode == 0x950
            && unconditional
            && self.main_exited
            && index >= self.last_call_target
            && index >= self.last_forward_target
        {
            return CaptureResult::Complete;
        }
        CaptureResult::Continue
    }

    #[must_use]
    pub fn last_forward_target(&self) -> u32 {
        self.last_forward_target
    }
    #[must_use]
    pub fn last_call_target(&self) -> u32 {
        self.last_call_target
    }
    #[must_use]
    pub fn computed_branch(&self) -> bool {
        self.computed_branch
    }
}

/// Evaluate only a bounded, uniform prologue. Unknown inputs or reachable traps reject the dispatch.
/// `read(bank, offset)` gives a constant buffer word.
#[must_use]
pub fn verify_trap_guards(
    prefix: &[Instruction],
    read: &mut dyn FnMut(u32, u32) -> Option<u32>,
) -> bool {
    if prefix.is_empty() {
        return true;
    }
    if prefix.len() > 256 {
        return false;
    }
    let mut regs = [None::<u32>; 256];
    let mut predicates = [None::<bool>; 8];
    regs[255] = Some(0);
    predicates[7] = Some(true);
    fn pred(predicates: &[Option<bool>; 8], code: u32) -> Option<bool> {
        predicates[(code & 7) as usize].map(|value| value != (code & 8 != 0))
    }
    let mut pc = 0usize;
    let mut steps = 0;
    while pc < prefix.len() {
        if steps >= 256 {
            return false;
        }
        steps += 1;
        let insn = &prefix[pc];
        let op = insn.bits(0, 12);
        let dest = insn.bits(16, 8) as usize;
        match pred(&predicates, insn.bits(12, 4)) {
            None => return false,
            Some(false) => {
                pc += 1;
                continue;
            }
            Some(true) => {}
        }
        // Bit 63 negates a 0x624 constant buffer addend; other forms keep rejecting it.
        let negated_cbuf = op == 0x624 && insn.bits(63, 1) != 0;
        let mut cbuf = || -> Option<u32> {
            if insn.bits(59, 4) != 0
                || (insn.bits(63, 1) != 0 && !negated_cbuf)
                || insn.bits(38, 16) % 4 != 0
            {
                return None;
            }
            read(insn.bits(54, 5), insn.bits(38, 16))
        };
        let mut operand = |which: u32| -> Option<u32> {
            if which == 0 {
                return regs[insn.bits(24, 8) as usize];
            }
            match insn.bits(9, 3) {
                1 => regs[insn.bits(32, 8) as usize],
                4 => Some(insn.words[1]),
                5 => cbuf(),
                _ => None,
            }
        };
        let value;
        match op {
            0x95c => return false,
            0x947 => {
                if insn.words[0] & 0xffff_0000 != 0
                    || insn.words[2] != 0x0380_0000
                    || insn.words[1] % 16 != 0
                {
                    return false;
                }
                let target = pc as i64 + 1 + i64::from(insn.words[1] as i32) / 16;
                if target <= pc as i64 {
                    return false;
                }
                if target >= prefix.len() as i64 {
                    return true;
                }
                pc = target as usize;
                continue;
            }
            0x388 => {
                // STS does not write registers used by the uniform guard.
                if insn.words[2] != 0 {
                    return false;
                }
                pc += 1;
                continue;
            }
            0x624 | 0x424 | 0x224 => {
                if insn.bits(24, 8) != 255
                    || insn.bits(64, 8) != 255
                    || insn.words[2] != 0x078e_00ff
                {
                    return false;
                }
                value = match op {
                    0x624 => cbuf().map(|value| {
                        if negated_cbuf { 0u32.wrapping_sub(value) } else { value }
                    }),
                    0x424 => Some(insn.words[1]),
                    _ => regs[insn.bits(32, 8) as usize],
                };
            }
            0x207 | 0x807 => {
                if insn.words[2] & !0x0780_0000 != 0 {
                    return false;
                }
                let Some(select) = pred(&predicates, insn.bits(87, 4)) else {
                    return false;
                };
                value = operand(u32::from(!select));
            }
            0x212 | 0x812 | 0xa12 => {
                if insn.words[2] & !0xffff != 0x078e_0000
                    || (op != 0x812 && insn.bits(62, 2) != 0)
                    || (op == 0x212 && insn.words[1] & !0xff != 0)
                {
                    return false;
                }
                let (a, b, c) = (operand(0), operand(1), regs[insn.bits(64, 8) as usize]);
                let (Some(a), Some(b), Some(c)) = (a, b, c) else {
                    return false;
                };
                let lut = insn.bits(72, 8);
                let mut result = 0;
                for bit in 0..32 {
                    let index = (a >> bit & 1) << 2 | (b >> bit & 1) << 1 | (c >> bit & 1);
                    result |= (lut >> index & 1) << bit;
                }
                value = Some(result);
            }
            0x210 | 0x810 | 0xa10 => {
                if insn.words[2] != 0x07ff_e0ff || (op != 0x810 && insn.bits(62, 2) != 0) {
                    return false;
                }
                let (Some(a), Some(b)) = (operand(0), operand(1)) else {
                    return false;
                };
                value = Some(a.wrapping_add(b));
            }
            0x20c | 0x80c | 0xa0c => {
                if insn.words[2] & !0x078e_7e00 != 0x0070_0070
                    || insn.bits(74, 2) > 2
                    || (op != 0x80c && insn.bits(62, 2) != 0)
                    || (op == 0x20c && insn.words[1] & !0xff != 0)
                {
                    return false;
                }
                let (a, b) = (operand(0), operand(1));
                let condition = pred(&predicates, insn.bits(87, 4));
                let (Some(a), Some(b), Some(condition)) = (a, b, condition) else {
                    return false;
                };
                let signed_compare = insn.bits(73, 1) != 0;
                let less = if signed_compare { (a as i32) < b as i32 } else { a < b };
                let equal = a == b;
                let comparisons =
                    [false, less, equal, less || equal, !less && !equal, !equal, !less, true];
                let comparison = comparisons[insn.bits(76, 3) as usize];
                let target = insn.bits(81, 3) as usize;
                if target != 7 {
                    predicates[target] = Some(match insn.bits(74, 2) {
                        0 => comparison && condition,
                        1 => comparison || condition,
                        _ => comparison != condition,
                    });
                }
                pc += 1;
                continue;
            }
            _ => return false,
        }
        if value.is_none() {
            return false;
        }
        if dest != 255 {
            regs[dest] = value;
        }
        pc += 1;
    }
    true
}

/// A native (Switch 2) program after capture. The shader cache keeps it so the environments built
/// for the program's pipelines don't capture it again.
#[derive(Clone, Debug, Default)]
pub struct LoweredNativeCode {
    pub native_program_key: u64,
    /// The shader header (none of a compute program), then the instructions, two words each.
    pub code: Vec<u64>,
    pub trap_prefix: Vec<Instruction>,
    /// Bytes of the native program that were read, header included.
    pub source_size: usize,
    /// Constant buffer holding the texture handles if the program requires one, otherwise !0
    /// (the engine's register value is used). nx2-shader names the bank with each handle, so it is
    /// always !0.
    pub texture_bound: u32,
}

/// What the lowering of a native program takes besides its instructions
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeLoweringInputs {
    pub geometry: bool,
    pub stage: Stage,
    /// Where the code is in guest memory. Only programs loading their own address read it (see
    /// loads_program_counter).
    pub native_code_address: u64,
}

/// Byte offsets of the trap instructions, whose guards the caller verifies before lowering
#[must_use]
pub fn native_trap_offsets(native: &[Instruction]) -> Vec<u32> {
    let traps = native.iter().enumerate().filter(|(_, instruction)| instruction.bits(0, 12) == 0x95c);
    traps.map(|(index, _)| (index * Instruction::SIZE) as u32).collect()
}

/// Whether the lowering puts the address of the code into it: geometry programs loading the
/// program counter
#[must_use]
pub fn loads_program_counter(native: &[Instruction], geometry: bool) -> bool {
    geometry && native.iter().any(|instruction| instruction.bits(0, 12) == 0x34e)
}

/// `Shader::Ampere::NativeProgramKey`
#[must_use]
pub fn native_program_key(source: &[Instruction]) -> u64 {
    let mut hash = 14_695_981_039_346_656_037u64;
    for instruction in source {
        for byte in instruction.words.iter().flat_map(|word| word.to_le_bytes()) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211);
        }
    }
    hash
}

/// Lays a captured program out as an environment's code. `verified_traps` are those of
/// native_trap_offsets. The fix-up for one game (`ApplyMkwZeroDepthFallback`) is left out.
#[must_use]
pub fn make_lowered_native_code(
    native: &[Instruction],
    header: &[u32],
    verified_traps: &[u32],
) -> LoweredNativeCode {
    let trap_count = verified_traps.last().map_or(0, |last| *last as usize / Instruction::SIZE + 1);
    let words = header.iter().chain(native.iter().flat_map(|instruction| &instruction.words));
    let words: Vec<u32> = words.copied().collect();
    let pairs = words.as_chunks::<2>().0;
    LoweredNativeCode {
        native_program_key: native_program_key(native),
        code: pairs.iter().map(|[low, high]| u64::from(*high) << 32 | u64::from(*low)).collect(),
        trap_prefix: native[..trap_count].to_vec(),
        source_size: size_of_val(header) + size_of_val(native),
        texture_bound: !0,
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
