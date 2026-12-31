//! Native Ampere-to-Maxwell shader lowering pass.
//!
//! Encoding reference: Mesa NAK `sm70_encode.rs` (MIT), Copyright 2022 Collabora, Ltd.

use super::geometry_exit::{
    GEOMETRY_EXIT_SETUP_INSTRUCTIONS, GeometryExitEnvelope, analyze_geometry_exit,
};
use super::instruction::Instruction;
use super::register_pressure::{RegisterPressure, prepare_register_pressure};

/// Maxwell `MOV32I` opcode prefix (`bits[63:56] = 0x01`).
const OP_MOV32I: u64 = 0x01u64 << 56;
/// Maxwell `LOP32I` opcode prefix (`bits[63:56] = 0x04`).
const OP_LOP32I: u64 = 0x04u64 << 56;

/// Tessellation stage context controlling attribute and patch access lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TessellationStage {
    /// Not a tessellation shader stage.
    #[default]
    None,
    /// Tessellation control (hull) shader stage.
    Control,
    /// Tessellation evaluation (domain) shader stage.
    Evaluation,
}

/// Configuration options controlling native Ampere-to-Maxwell lowering.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoweringOptions<'a> {
    /// Whether the input program is a geometry shader stage.
    pub geometry: bool,
    /// Whether to emit compact software HMMA pseudo-instructions instead of unrolled warp loops.
    pub tensor: bool,
    /// Base guest GPU VA of the native program (used by `0x34e` PC loads in geometry shaders).
    pub native_code_address: u64,
    /// Byte offsets of `0x95c` trap instructions proven unreachable by uniform guard analysis.
    pub verified_traps: &'a [u32],
    /// Tessellation stage selector for attribute/patch validation.
    pub tessellation_stage: TessellationStage,
}

/// Output of lowering a native Ampere shader program into canonical Maxwell instructions.
#[derive(Debug, Clone)]
pub struct LoweredProgram {
    /// Lowered 64-bit Maxwell instructions (without scheduling/control words).
    pub instructions: Vec<u64>,
    /// Starting index in `instructions` for each consumed native Ampere instruction.
    pub source_instruction_offsets: Vec<u32>,
    /// Byte size of the consumed native Ampere program.
    pub source_size: u32,
    /// Constant buffer binding required for bound texture/surface descriptors, or `u32::MAX` if unset.
    pub required_texture_buffer: u32,
    /// Number of mirrored high uniform registers (`UR28+`) required below `R216` on a retry pass.
    pub high_uniform_registers: u32,
    /// Byte offset of the failing native instruction when `error` is non-empty.
    pub error_offset: u32,
    /// Empty string on success, or a static diagnostic describing why lowering failed.
    pub error: &'static str,
}

impl Default for LoweredProgram {
    #[inline]
    fn default() -> Self {
        Self {
            instructions: Vec::new(),
            source_instruction_offsets: Vec::new(),
            source_size: 0,
            required_texture_buffer: u32::MAX,
            high_uniform_registers: 0,
            error_offset: 0,
            error: "",
        }
    }
}

impl LoweredProgram {
    /// Returns `true` if lowering succeeded with no error.
    #[inline]
    pub fn is_ok(&self) -> bool {
        self.error.is_empty()
    }
}

#[derive(Debug, Clone, Copy)]
struct Relocation {
    output_index: u32,
    target: i64,
    call: bool,
    output_target: u32,
}

#[derive(Debug, Clone, Copy)]
struct HalfSource {
    reg: u32,
    swizzle: u32,
    absolute: bool,
    negate: bool,
}

struct LoweringCtx<'a> {
    result: &'a mut LoweredProgram,
    insn: Instruction,
    predicate: u64,
    dest: u64,
    high_uniforms: u32,
    high_uniform_base: u32,
    operand_error: &'static str,
}

impl<'a> LoweringCtx<'a> {
    #[inline]
    fn emit(&mut self, word: u64) {
        self.result.instructions.push(word);
    }

    #[inline]
    fn base(&self, opcode_bits: u64) -> u64 {
        opcode_bits | self.predicate | self.dest
    }

    /// UR0-UR21 live in R216-R237 and UR22-UR27 in R240-R245 (R239 holds the uniform
    /// predicates), so even/odd pairs stay adjacent; UR28 and up live below R216. Sites that
    /// still check `reg < 16` rely on UR0-UR15 being R216-R231.
    #[inline]
    fn uniform_register(&mut self, reg: u32) -> u32 {
        if reg < 22 {
            return 216 + reg;
        }
        if reg < 28 {
            return 218 + reg;
        }
        if reg == 63 {
            return 255;
        }
        if reg < 63 && reg - 28 < self.high_uniforms {
            return self.high_uniform_base + (reg - 28);
        }
        if reg < 63 {
            self.result.high_uniform_registers =
                self.result.high_uniform_registers.max((reg - 26) & !1u32);
        }
        u32::MAX
    }

    // Banks 24-31 are 256-byte root tables. Maxwell has 18 banks, so they are read from bank 17,
    // one after another: bank 24 + n at byte n * 256. A direct offset past its table is rejected.
    // An indexed form's offset is a signed displacement, as is Maxwell LDC's, which adds the index
    // without wrapping outside .IS, so the displacement plus the table's base must stay <= 0x7fff.
    #[inline]
    fn root_bank(&self) -> bool {
        self.insn.bits(54, 5) >= 24
    }

    #[inline]
    fn bank(&self) -> u32 {
        if self.root_bank() { 17 } else { self.insn.bits(54, 5) }
    }

    #[inline]
    fn table_base(&self) -> u32 {
        if self.root_bank() { (self.insn.bits(54, 5) - 24) * 256 } else { 0 }
    }

    #[inline]
    fn cbuf_offset(&self) -> u32 {
        self.insn.bits(38, 16).wrapping_add(self.table_base()) & 0xffff
    }

    #[inline]
    fn direct_cbuf_in_table(&self) -> bool {
        !self.root_bank() || self.insn.bits(38, 16) < 256
    }

    #[inline]
    fn tex_word_in_range(&self) -> bool {
        if self.root_bank() {
            self.insn.bits(40, 14) < 64
        } else {
            self.insn.bits(40, 14) <= 0x1fff
        }
    }

    #[inline]
    fn tex_word_offset(&self) -> u32 {
        self.insn.bits(40, 14) + self.table_base() / 4
    }

    #[inline]
    fn indexed_cbuf_in_range(&self) -> bool {
        i32::from(self.insn.bits(38, 16) as u16 as i16) + (self.table_base() as i32) <= 0x7fff
    }

    #[inline]
    fn cbuf(&self) -> u64 {
        (u64::from(self.cbuf_offset() / 4) << 20) | (u64::from(self.bank()) << 34)
    }

    #[inline]
    fn valid_cbuf(&self) -> bool {
        self.insn.bits(91, 1) == 0
            && self.bank() < 18
            && self.direct_cbuf_in_table()
            && self.insn.bits(38, 16).is_multiple_of(4)
    }

    /// Ampere bindless constant buffer operand (`cx[URn][offset]`, bit 91 set).
    /// The 64-bit descriptor in `URn..URn+1` packs `(gpu_va >> 4)` in bits 0..44 and
    /// `(size >> 4)` in bits 45..62. Decodes the 49-bit GPU VA into scratch R248..R249
    /// and loads via `LDG.E`.
    fn emit_bindless_cbuf(
        &mut self,
        ur_index: u32,
        byte_offset: u32,
        target: u32,
        width: u32,
    ) -> bool {
        if ur_index >= 63 || (ur_index & 1) != 0 || self.insn.bits(54, 5) != 0 {
            return false;
        }
        let alignment = if width < 4 { 1u32 << (width / 2) } else { 4 };
        if !byte_offset.is_multiple_of(alignment) {
            return false;
        }
        let ur_lo = self.uniform_register(ur_index);
        let ur_hi = self.uniform_register(ur_index + 1);
        if ur_lo == u32::MAX || ur_hi == u32::MAX || ur_lo == 255 || ur_hi == 255 {
            return false;
        }
        let predicate = self.predicate;
        self.emit(OP_LOP32I | predicate | 249 | (u64::from(ur_hi) << 8) | (0x1fffu64 << 20));
        self.emit(0x3848_0000_0000_0000 | predicate | 249 | (249u64 << 8) | (4u64 << 20));
        self.emit(
            0x3828_0000_0000_0000 | predicate | 248 | (u64::from(ur_lo) << 8) | (28u64 << 20),
        );
        self.emit(
            0x5c40_0000_0000_0000
                | predicate
                | 249
                | (249u64 << 8)
                | (248u64 << 20)
                | (1u64 << 41)
                | (7u64 << 48),
        );
        self.emit(0x3848_0000_0000_0000 | predicate | 248 | (u64::from(ur_lo) << 8) | (4u64 << 20));
        self.emit(
            0xeed0_0000_0000_0000
                | predicate
                | u64::from(target)
                | (248u64 << 8)
                | (u64::from(byte_offset) << 20)
                | (1u64 << 45)
                | (u64::from(width) << 48),
        );
        true
    }

    /// Bound Maxwell texture instructions share one descriptor constant buffer per program.
    #[inline]
    fn bind_texture_buffer(&mut self, binding: u32) -> bool {
        if self.result.required_texture_buffer != u32::MAX
            && self.result.required_texture_buffer != binding
        {
            return false;
        }
        self.result.required_texture_buffer = binding;
        true
    }

    #[inline]
    fn save_predicate(&mut self, mask: u32) {
        self.emit(0x38e8_0000_0007_0000 | 253 | (255u64 << 8) | (u64::from(mask) << 20));
    }

    #[inline]
    fn restore_predicate(&mut self, mask: u32) {
        self.emit(0x38f0_0000_0007_0000 | (253u64 << 8) | (u64::from(mask) << 20));
    }

    /// `Pd = LUT(a, b, c)` over predicate operands (`index | negate << 3`): each input becomes
    /// `0` or `~0` (`SEL`), and `LOP3` sets `Pd` when the result is nonzero.
    #[allow(clippy::too_many_arguments)]
    fn predicate_lut(
        &mut self,
        mut lut: u32,
        a: u32,
        b: u32,
        c: u32,
        target: u32,
        uniform_c: bool,
        second_target: u32,
        mut second_lut: u32,
    ) {
        let predicate = self.predicate;
        let inputs = [a, b, c];
        for (i, &inp) in inputs.iter().enumerate() {
            if i == 2 && uniform_c {
                // UPn from R239 bit 6-n as 0 or ~0 (UPT is ~0); a negation flips the table.
                if (c & 7) == 7 {
                    self.emit(
                        OP_MOV32I | predicate | 252 | (15u64 << 12) | (u64::from(u32::MAX) << 20),
                    );
                } else {
                    self.emit(
                        0x3800_0000_0000_0000
                            | predicate
                            | 252
                            | (239u64 << 8)
                            | (u64::from((6 - (c & 7)) | (1u32 << 8)) << 20),
                    );
                    self.emit(
                        0x5c10_0000_0000_0000
                            | predicate
                            | 252
                            | (255u64 << 8)
                            | (252u64 << 20)
                            | (1u64 << 48),
                    );
                }
                if (c & 8) != 0 {
                    lut = ((lut & 0x55) << 1) | ((lut & 0xaa) >> 1);
                    second_lut = ((second_lut & 0x55) << 1) | ((second_lut & 0xaa) >> 1);
                }
                continue;
            }
            self.emit(
                0x38a0_0000_0000_0000
                    | predicate
                    | (250 + i as u64)
                    | (255u64 << 8)
                    | (0x7ffffu64 << 20)
                    | (1u64 << 56)
                    | (u64::from(inp ^ 8u32) << 39),
            );
        }
        if second_target != 7 {
            let first_mask = if target == 7 { 0u32 } else { 1u32 << target };
            let second_mask = 1u32 << second_target;
            for i in 0..2u32 {
                let reg = 248 + i;
                self.emit(
                    0x5be0_0000_0000_0000
                        | predicate
                        | u64::from(reg)
                        | (250u64 << 8)
                        | (251u64 << 20)
                        | (u64::from(if i == 0 { lut } else { second_lut }) << 28)
                        | (252u64 << 39)
                        | (7u64 << 48),
                );
                self.emit(
                    OP_LOP32I
                        | predicate
                        | u64::from(reg)
                        | (u64::from(reg) << 8)
                        | (u64::from(if i == 0 { first_mask } else { second_mask }) << 20),
                );
            }
            self.emit(
                0x5c40_0000_0000_0000
                    | predicate
                    | 248
                    | (248u64 << 8)
                    | (249u64 << 20)
                    | (1u64 << 41)
                    | (7u64 << 48),
            );
            self.emit(
                0x38f0_0000_0000_0000
                    | predicate
                    | (248u64 << 8)
                    | (u64::from(first_mask | second_mask) << 20),
            );
            return;
        }
        self.emit(
            0x5be0_0000_0000_0000
                | predicate
                | 255
                | (250u64 << 8)
                | (251u64 << 20)
                | (u64::from(lut) << 28)
                | (3u64 << 36)
                | (252u64 << 39)
                | (u64::from(target) << 48),
        );
    }

    #[inline]
    fn mov_imm(&mut self, reg: u32, value: u32) {
        self.emit(
            OP_MOV32I | self.predicate | u64::from(reg) | (15u64 << 12) | (u64::from(value) << 20),
        );
    }

    fn materialize(
        &mut self,
        kind: u32,
        mut reg: u32,
        scratch: u32,
        absolute: bool,
        negate: bool,
    ) -> u32 {
        let predicate = self.predicate;
        if kind == 3 {
            let mapped = self.uniform_register(reg);
            if mapped == u32::MAX {
                self.operand_error = "native uniform source register";
                return 255;
            }
            reg = mapped;
        } else if kind == 1 {
            self.mov_imm(scratch, self.insn.words[1]);
            reg = scratch;
        } else if kind == 2 {
            if self.insn.bits(91, 1) != 0 {
                if !self.emit_bindless_cbuf(
                    self.insn.bits(32, 6),
                    self.insn.bits(38, 16),
                    scratch,
                    4,
                ) {
                    self.operand_error = "native bindless constant buffer address";
                    return 255;
                }
            } else {
                if !self.valid_cbuf() {
                    self.operand_error = "native constant buffer address";
                    return 255;
                }
                let cbuf = self.cbuf();
                self.emit(
                    0x4c98_0000_0000_0000 | predicate | u64::from(scratch) | (15u64 << 39) | cbuf,
                );
            }
            reg = scratch;
        }
        if absolute || negate {
            if reg != scratch {
                self.emit(
                    0x5c98_0000_0000_0000
                        | predicate
                        | u64::from(scratch)
                        | (u64::from(reg) << 20)
                        | (15u64 << 39),
                );
            }
            if absolute {
                self.emit(
                    OP_LOP32I
                        | predicate
                        | u64::from(scratch)
                        | (u64::from(scratch) << 8)
                        | (0x7fff_ffffu64 << 20),
                );
            }
            if negate {
                self.emit(
                    OP_LOP32I
                        | predicate
                        | u64::from(scratch)
                        | (u64::from(scratch) << 8)
                        | (0x8000_0000u64 << 20)
                        | (2u64 << 53),
                );
            }
            reg = scratch;
        }
        reg
    }

    fn operand(&mut self, which: u32, floating: bool) -> u32 {
        let form = self.insn.bits(9, 3);
        let mut reg = 0u32;
        let mut kind = 0u32;
        let mut abs = 0u32;
        let mut neg = 0u32;
        if which == 0 {
            reg = self.insn.bits(24, 8);
            abs = self.insn.bits(73, 1);
            neg = self.insn.bits(72, 1);
        } else {
            if form == 0 {
                self.operand_error = "native ALU source form";
                return 255;
            }
            let wide = if which == 1 {
                form == 4 || form == 5 || form == 6
            } else {
                form == 2 || form == 3 || form == 7
            };
            if wide {
                kind = if form == 6 || form == 7 {
                    3
                } else if form == 4 || form == 2 {
                    1
                } else {
                    2
                };
                if kind == 3 {
                    reg = self.insn.bits(32, 8);
                }
                if kind == 2 || kind == 3 {
                    abs = self.insn.bits(62, 1);
                    neg = self.insn.bits(63, 1);
                }
            } else {
                let upper = if which == 1 { form == 2 || form == 3 || form == 7 } else { true };
                reg = self.insn.bits(if upper { 64 } else { 32 }, 8);
                abs = self.insn.bits(if upper { 74 } else { 62 }, 1);
                neg = self.insn.bits(if upper { 75 } else { 63 }, 1);
            }
        }
        self.materialize(kind, reg, 250 + which, floating && abs != 0, floating && neg != 0)
    }

    fn half_source(&mut self, which: u32) -> HalfSource {
        if which == 0 {
            return HalfSource {
                reg: self.insn.bits(24, 8),
                swizzle: self.insn.bits(74, 2),
                absolute: self.insn.bits(73, 1) != 0,
                negate: self.insn.bits(72, 1) != 0,
            };
        }
        let form = self.insn.bits(9, 3);
        let wide = if which == 1 { form == 4 || form == 5 } else { form == 2 || form == 3 };
        if wide {
            let immediate = form == 2 || form == 4;
            let reg =
                self.materialize(if immediate { 1 } else { 2 }, 255, 250 + which, false, false);
            return HalfSource {
                reg,
                swizzle: if immediate { 0 } else { self.insn.bits(60, 2) },
                absolute: !immediate && self.insn.bits(62, 1) != 0,
                negate: !immediate && self.insn.bits(63, 1) != 0,
            };
        }
        let upper = which == 2 || form == 2 || form == 3;
        HalfSource {
            reg: self.insn.bits(if upper { 64 } else { 32 }, 8),
            swizzle: self.insn.bits(if upper { 81 } else { 60 }, 2),
            absolute: self.insn.bits(if upper { 83 } else { 62 }, 1) != 0,
            negate: self.insn.bits(if upper { 84 } else { 63 }, 1) != 0,
        }
    }

    fn extract_half(&mut self, source: HalfSource, lane: u32, target: u32) {
        let high = source.swizzle == 3 || (source.swizzle == 0 && lane == 1);
        self.emit(
            0x5ca8_0000_0000_0000
                | self.predicate
                | u64::from(target)
                | (2u64 << 8)
                | (u64::from(if source.swizzle == 1 { 2u32 } else { 1u32 }) << 10)
                | (u64::from(source.reg) << 20)
                | (u64::from(high) << 41)
                | (u64::from(source.negate) << 45)
                | (u64::from(source.absolute) << 49),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn xmad(
        &mut self,
        target: u32,
        a: u32,
        b: u32,
        c: u32,
        a_high: bool,
        b_high: bool,
        mode: u32,
        immediate: bool,
    ) {
        let b_field = if immediate { (b >> if b_high { 16 } else { 0 }) & 0xffff } else { b };
        self.emit(
            (if immediate { 0x3600_0000_0000_0000u64 } else { 0x5b00_0000_0000_0000u64 })
                | self.predicate
                | u64::from(target)
                | (u64::from(a) << 8)
                | (u64::from(b_field) << 20)
                | (u64::from(!immediate && b_high) << 35)
                | (u64::from(c) << 39)
                | (u64::from(mode) << 50)
                | (u64::from(a_high) << 53),
        );
    }

    fn multiply_low(&mut self, a: u32, b: u32, c: u32, immediate: bool) {
        self.xmad(250, a, b, c, false, false, 0, immediate);
        self.xmad(251, a, b, 255, true, false, 0, immediate);
        self.xmad(251, a, b, 251, false, true, 0, immediate);
        let word =
            self.base(0x5c18_0000_0000_0000) | (251u64 << 8) | (250u64 << 20) | (16u64 << 39);
        self.emit(word);
    }

    fn right_shift_u64_low(&mut self, target: u32, low: u32, high: u32, shift: u32) {
        let predicate = self.predicate;
        self.mov_imm(250, 32);
        self.emit(
            0x5c10_0000_0000_0000
                | predicate
                | 251
                | (250u64 << 8)
                | (u64::from(shift) << 20)
                | (1u64 << 48),
        );
        self.emit(
            0x5c28_0000_0000_0000
                | predicate
                | 250
                | (u64::from(low) << 8)
                | (u64::from(shift) << 20),
        );
        self.emit(
            0x5c48_0000_0000_0000 | predicate | 251 | (u64::from(high) << 8) | (251u64 << 20),
        );
        self.emit(
            0x5c40_0000_0000_0000
                | predicate
                | 250
                | (250u64 << 8)
                | (251u64 << 20)
                | (1u64 << 41)
                | (7u64 << 48),
        );
        self.emit(
            0x1c00_0000_0000_0000
                | predicate
                | 251
                | (u64::from(shift) << 8)
                | (0xffff_ffe0u64 << 20),
        );
        self.emit(
            0x5c28_0000_0000_0000 | predicate | 251 | (u64::from(high) << 8) | (251u64 << 20),
        );
        self.emit(
            0x5c40_0000_0000_0000
                | predicate
                | u64::from(target)
                | (250u64 << 8)
                | (251u64 << 20)
                | (1u64 << 41)
                | (7u64 << 48),
        );
    }

    fn lower_f2i(&mut self, opcode: u32) -> Result<(), &'static str> {
        let mode = self.insn.words[2] & !(if opcode == 0xd05 { 0x0800_0000 } else { 0 });
        let signed_half = opcode == 0x305 && (mode == 0x0010_3100 || mode == 0x0010_7100);
        let half_short_trunc = opcode == 0x305 && mode == 0x0010_e800;
        let half = signed_half
            || half_short_trunc
            || (opcode == 0x305 && (mode & !0x100u32) == 0x0010_f000);
        let small = (mode & !0xc000u32) == 0x0021_2800;
        let short_trunc =
            opcode == 0x305 && ((mode & !0x100u32) == 0x0021_e800 || half_short_trunc);
        // Bit 62: |Rs| on the register form, and |c[..]| on the constant-buffer form; bit 63
        // negates either.
        let absolute = opcode != 0xd05 && !half && self.insn.bits(62, 1) != 0;
        let negate = opcode != 0xd05 && !half && self.insn.bits(63, 1) != 0;
        let byte = (mode & !0x10100u32) == 0x0020_e000;
        let word = (mode & !0x1c100u32) == 0x0020_3000;
        let extended_word = word
            && (self.insn.bits(78, 2) == 2
                || (self.insn.bits(78, 2) == 3 && self.insn.bits(80, 1) == 0));
        if (!half && !small && !short_trunc && !byte && !word)
            || (signed_half
                && (self.insn.bits(24, 8) != 0 || (self.insn.words[3] & 0xc000_01ff) != 0))
            || ((byte || small || short_trunc || extended_word)
                && (self.insn.bits(24, 8) != 0
                    || (self.insn.words[3] & 0xc000_01ff) != 0
                    || (opcode == 0xb05 && small && self.insn.bits(59, 3) != 0)
                    || self.insn.bits(91, 1) != u32::from(opcode == 0xd05)))
            || (opcode != 0xb05
                && (self.insn.words[1]
                    & !(if half {
                        0x1000_00ff
                    } else {
                        0xff | if absolute { 0x4000_0000 } else { 0 }
                            | if negate { 0x8000_0000 } else { 0 }
                    }))
                    != 0)
            || (opcode == 0xd05 && self.uniform_register(self.insn.bits(32, 8)) == u32::MAX)
        {
            return Err("native float-to-integer conversion mode");
        }
        let is_signed = self.insn.bits(72, 1) != 0;
        let mut source = if opcode == 0xb05 {
            self.materialize(2, 0, 252, absolute, negate)
        } else if opcode == 0xd05 {
            self.uniform_register(self.insn.bits(32, 8))
        } else {
            self.insn.bits(32, 8)
        };
        if half {
            let swz = if self.insn.bits(60, 1) != 0 { 3 } else { 2 };
            self.extract_half(
                HalfSource { reg: source, swizzle: swz, absolute: false, negate: false },
                0,
                252,
            );
            source = 252;
        }
        if opcode == 0x305 && (absolute || negate) {
            source = self.materialize(0, source, 249, absolute, negate);
        }
        let predicate = self.predicate;
        let dest = self.dest;
        if signed_half {
            self.mov_imm(253, 0x4780_0000);
            self.emit(
                0x5800_0000_0000_0000
                    | predicate
                    | 250
                    | (252u64 << 8)
                    | (253u64 << 20)
                    | (7u64 << 39)
                    | (1u64 << 48)
                    | (1u64 << 54),
            );
            self.emit(
                0x5800_0000_0000_0000
                    | predicate
                    | 251
                    | (252u64 << 8)
                    | (253u64 << 20)
                    | (7u64 << 39)
                    | (4u64 << 48),
            );
            self.mov_imm(253, 0xc780_0000);
            self.emit(
                0x5800_0000_0000_0000
                    | predicate
                    | 253
                    | (252u64 << 8)
                    | (253u64 << 20)
                    | (7u64 << 39)
                    | (1u64 << 48),
            );
            self.emit(
                0x5c40_0000_0000_0000
                    | predicate
                    | 252
                    | (252u64 << 8)
                    | (250u64 << 20)
                    | (7u64 << 48),
            );
            let w = self.base(0x5cb0_0000_0000_0000)
                | (2u64 << 8)
                | (2u64 << 10)
                | (1u64 << 12)
                | (252u64 << 20)
                | (u64::from(self.insn.bits(78, 2)) << 39);
            self.emit(w);
            self.mov_imm(250, 0x7fff_ffff);
            self.emit(
                0x5c40_0000_0000_0000
                    | predicate
                    | 251
                    | (251u64 << 8)
                    | (250u64 << 20)
                    | (7u64 << 48),
            );
            self.mov_imm(250, 0x8000_0000);
            self.emit(
                0x5c40_0000_0000_0000
                    | predicate
                    | 253
                    | (253u64 << 8)
                    | (250u64 << 20)
                    | (7u64 << 48),
            );
            let w1 = self.base(0x5c40_0000_0000_0000)
                | (dest << 8)
                | (251u64 << 20)
                | (1u64 << 41)
                | (7u64 << 48);
            self.emit(w1);
            let w2 = self.base(0x5c40_0000_0000_0000)
                | (dest << 8)
                | (253u64 << 20)
                | (1u64 << 41)
                | (7u64 << 48);
            self.emit(w2);
            return Ok(());
        }
        if byte {
            self.emit(
                0x5800_0000_0000_0000
                    | predicate
                    | 250
                    | (u64::from(source) << 8)
                    | (u64::from(source) << 20)
                    | (7u64 << 39)
                    | (7u64 << 48),
            );
            self.emit(
                0x5c40_0000_0000_0000
                    | predicate
                    | 250
                    | (u64::from(source) << 8)
                    | (250u64 << 20)
                    | (7u64 << 48),
            );
            self.mov_imm(252, if is_signed { 0xc300_0000 } else { 0 });
            self.emit(
                0x5c60_0000_0000_0000
                    | predicate
                    | 250
                    | (250u64 << 8)
                    | (252u64 << 20)
                    | (15u64 << 39),
            );
            self.mov_imm(252, if is_signed { 0x42fe_0000 } else { 0x437f_0000 });
            self.emit(
                0x5c60_0000_0000_0000
                    | predicate
                    | 250
                    | (250u64 << 8)
                    | (252u64 << 20)
                    | (7u64 << 39),
            );
            source = 250;
        } else if !is_signed {
            // Clear NaNs without consuming a guest predicate. Clamp the conversion below 2^32,
            // retaining an overflow mask for saturation.
            self.emit(
                0x5800_0000_0000_0000
                    | predicate
                    | 250
                    | (u64::from(source) << 8)
                    | (u64::from(source) << 20)
                    | (7u64 << 39)
                    | (7u64 << 48),
            );
            self.emit(
                0x5c40_0000_0000_0000
                    | predicate
                    | 250
                    | (u64::from(source) << 8)
                    | (250u64 << 20)
                    | (7u64 << 48),
            );
            if !small && !short_trunc {
                self.mov_imm(252, 0x4f80_0000);
                self.emit(
                    0x5800_0000_0000_0000
                        | predicate
                        | 251
                        | (250u64 << 8)
                        | (252u64 << 20)
                        | (7u64 << 39)
                        | (6u64 << 48),
                );
                self.mov_imm(252, 0x4f7f_ffff);
                self.emit(
                    0x5c60_0000_0000_0000
                        | predicate
                        | 250
                        | (250u64 << 8)
                        | (252u64 << 20)
                        | (7u64 << 39),
                );
            }
            source = 250;
        }
        let w = self.base(0x5cb0_0000_0000_0000)
            | (u64::from(if small || short_trunc { 1u32 } else { 2u32 }) << 8)
            | (2u64 << 10)
            | (u64::from(is_signed) << 12)
            | (u64::from(source) << 20)
            | (u64::from(self.insn.bits(78, 2)) << 39)
            | (u64::from(self.insn.bits(80, 1)) << 44);
        self.emit(w);
        if !is_signed && !small && !short_trunc && !byte {
            let w_sat = self.base(0x5c40_0000_0000_0000)
                | (dest << 8)
                | (251u64 << 20)
                | (1u64 << 41)
                | (7u64 << 48);
            self.emit(w_sat);
        }
        Ok(())
    }
}

#[inline]
fn address_of(index: u32) -> u32 {
    0x50u32 + index * 8 + ((index + 1) / 3) * 8
}

#[inline]
fn fail_program(mut result: LoweredProgram, index: u32, reason: &'static str) -> LoweredProgram {
    result.instructions.clear();
    result.source_instruction_offsets.clear();
    result.error_offset = index * (std::mem::size_of::<Instruction>() as u32);
    result.error = reason;
    result
}

fn finish_program(
    mut result: LoweredProgram,
    relocations: &[Relocation],
    index: u32,
) -> LoweredProgram {
    for relocation in relocations {
        if relocation.target > i64::from(index) {
            return fail_program(result, index, "native branch or call leaves captured program");
        }
        let target = if relocation.output_target != u32::MAX {
            relocation.output_target
        } else {
            result.source_instruction_offsets[relocation.target as usize]
        };
        let relative =
            i64::from(address_of(target)) - i64::from(address_of(relocation.output_index)) - 8;
        if !(-0x80_0000..=0x7f_ffff).contains(&relative) {
            return fail_program(result, index, "lowered branch distance");
        }
        result.instructions[relocation.output_index as usize] |=
            ((relative as u64) & 0xff_ffff) << 20;
    }
    result.source_size = (index + 1) * (std::mem::size_of::<Instruction>() as u32);
    result
}

fn write_count(instruction: &Instruction) -> Option<u32> {
    match instruction.bits(0, 12) {
        0x202 | 0x802 | 0x803 | 0x424 | 0x724 | 0x824 | 0xe24 | 0x227
        // IMAD (0x224), its uniform-guard form (0x8a4, lowered to 0x824), USHF (0x899,
        // lowered to one SHR/SHL), and uniform-register LEA (0xc11, as 0xc12) write only Rd.
        | 0x224 | 0x8a4 | 0x899 | 0xc11
        | 0x810 | 0x819 | 0x845 | 0x906 | 0x820
        | 0x812 | 0x589
        | 0x212 | 0x207 | 0x807 | 0xa07 | 0xc07
        | 0x208 | 0x808 | 0xa08 | 0xc08
        | 0x220 | 0xa20 | 0x221 | 0x421 | 0x621
        | 0x223 | 0x423 | 0x623 | 0x823 | 0xa23
        | 0x243 | 0x245 | 0x306
        | 0x919 | 0xc12 | 0x300 | 0x210 | 0x308 => {
            Some(if instruction.bits(16, 8) == 255 { 0 } else { 1 })
        }
        0x225 | 0x625 | 0x825 | 0xa28 | 0x228 | 0x22b | 0xa2b | 0x62b | 0x229 | 0x629 => Some(2),
        0x21a => Some(if instruction.bits(16, 8) == 255 { 0 } else { 1 }),
        0x310 | 0x312 | 0x305 => Some(if instruction.bits(75, 2) == 3 { 2 } else { 1 }),
        0x83b => {
            let sel = instruction.bits(72, 2);
            if sel == 3 {
                None
            } else {
                Some(1u32 << sel)
            }
        }
        0x381 | 0x980 | 0x981 | 0x984 | 0xb82 => {
            let width = instruction.bits(73, 3);
            if width > 6 {
                None
            } else if width == 6 {
                Some(4)
            } else if width == 5 {
                Some(2)
            } else {
                Some(1)
            }
        }
        0x20c | 0x80c | 0x81c | 0x387 | 0x388 | 0xb1d | 0x348 | 0x918 | 0x886 | 0x95b | 0xf55
        | 0xf56 => Some(0),
        _ => None,
    }
}

/// Lowers native Ampere instructions to canonical Maxwell instructions with a fixed reservation
/// of `high_uniforms` GPRs below `R216` for `UR28+` mirroring.
///
/// Only operations whose semantics are representable by the Maxwell frontend are lowered.
/// Scheduling/control words are added by the environment adapter.
pub fn lower_to_maxwell_with(
    code: &[Instruction],
    high_uniforms: u32,
    options: LoweringOptions<'_>,
) -> LoweredProgram {
    let geometry_stage = options.geometry;
    let compact_matrix = options.tensor;
    let verified_traps = options.verified_traps;
    let tessellation_stage = options.tessellation_stage;
    let native_code_address = options.native_code_address;
    let mut result = LoweredProgram::default();
    // UR28 and up (when used) live just below R216: UR28 at R(216 - high_uniforms).
    let high_uniform_base = 216u32.wrapping_sub(high_uniforms);
    let mut relocations: Vec<Relocation> = Vec::new();
    let barrier_tokens: Vec<u32> = Vec::new();
    let mut call_targets: Vec<u32> = Vec::new();
    let mut call_links: Vec<u32> = Vec::new();
    let mut main_exited = false;
    let mut exit_seen = false;
    let mut predicated_exit_seen = false;
    let mut previous_unconditional_backward_branch = false;
    let mut last_reconvergence_target: i64 = 0;
    // A jump table ends at its self-branch rather than an EXIT.
    let mut computed_branch = false;
    let mut uses_uniform_bank = false;
    let uses_async_copy = code.iter().any(|instruction| instruction.bits(0, 12) == 0xfae);
    // Local and shared stores, shared atomics and copies to shared memory: without them no
    // generic address of the program can hold anything in the local or shared memory window.
    let writes_memory_windows = uses_async_copy
        || code.iter().any(|instruction| {
            matches!(
                instruction.bits(0, 12),
                0x387 | 0x987 | 0x388 | 0x988 | 0x38c | 0x98c | 0x38d | 0x98d
            )
        });

    for instruction in code {
        let op = instruction.bits(0, 12);
        uses_uniform_bank |= op == 0xf66 || op == 0xf6c || op == 0xf6f;
        uses_uniform_bank |= op == 0xc3e || op == 0x499 || op == 0x2bf || op == 0x4a4;
        uses_uniform_bank |=
            op == 0x987 || ((op == 0x387 || op == 0x983) && instruction.bits(91, 1) != 0);
        uses_uniform_bank |= op == 0x3c4
            || op == 0x2bd
            || op == 0x896
            || op == 0xf60
            || op == 0xc11
            || op == 0xd08
            || op == 0xc0c
            || op == 0x986
            || op == 0x9a8
            || op == 0xc12
            || op == 0xc17
            || op == 0xe24
            || op == 0xc24
            || op == 0xd00
            || op == 0xd09
            || op == 0x9c3
            || op == 0xc45
            || op == 0x2a4
            || op == 0x891
            || op == 0x890
            || op == 0x290
            || op == 0x28c
            || op == 0x88c
            || op == 0x287
            || op == 0x887
            || op == 0x958
            || op == 0xab9
            || op == 0xabb
            || op == 0x899
            || op == 0xc20
            || op == 0xe21
            || op == 0xe23
            || op == 0xc02
            || op == 0x886
            || op == 0x3c2
            || op == 0xc82
            || op == 0x882
            || op == 0x292
            || op == 0x892
            || op == 0x291
            || op == 0x981
            || (op == 0x980 && instruction.bits(91, 1) != 0)
            || op == 0xc13
            || op == 0xc10
            || op == 0xc23
            || op == 0x526
            || op == 0x2be
            || op == 0x8a4
            || op == 0xd05
            || (op == 0x984 && instruction.bits(91, 1) != 0)
            || (op == 0x988 && instruction.bits(91, 1) != 0)
            || op == 0x89c
            || op == 0x883
            || op == 0x2a5
            || op == 0xd06
            || op == 0xf63
            || op == 0xf66
            || op == 0xf69
            || op == 0xc0b
            || op == 0x8a5
            || op == 0x299
            || op == 0x89a
            || op == 0xc09
            || op == 0xc07
            || op == 0xc08
            || (op == 0x81c && instruction.bits(67, 1) != 0)
            || op == 0xc0a
            || (op == 0x83b && instruction.bits(91, 1) != 0)
            || (((op & 0xe00) == 0xa00 || (op & 0xe00) == 0x600) && instruction.bits(91, 1) != 0);
    }

    if code.is_empty() || code.len() > 65536 {
        return fail_program(result, 0, "invalid native program size");
    }

    let mut geometry_exit: Option<GeometryExitEnvelope> = None;
    if code[0].bits(0, 12) == 0x34e {
        if !geometry_stage {
            return fail_program(result, 0, "native program counter load outside geometry stage");
        }
        let env = analyze_geometry_exit(code);
        if !env.is_ok() {
            let err_idx = env.error_offset / (std::mem::size_of::<Instruction>() as u32);
            return fail_program(result, err_idx, env.error);
        }
        geometry_exit = Some(env);
    }

    let mut control_entries = vec![false; code.len()];
    let mut dead_instructions = vec![false; code.len()];
    let mut checked_returns = vec![false; code.len()];
    let mut bounded_links = vec![u32::MAX; code.len()];
    let mut direct_targets = vec![u32::MAX; code.len()];
    let mut control_edges: Vec<(u32, u32)> = Vec::new();
    let mut bounded_control = !geometry_stage;
    control_entries[0] = true;

    let ordinary_operands = |instruction: &Instruction| -> bool {
        let limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
        for bit in [16u32, 24, 32, 64] {
            if bit == 32 && instruction.bits(9, 3) != 1 {
                continue;
            }
            let reg = instruction.bits(bit, 8);
            if reg >= limit && reg != 255 {
                return false;
            }
        }
        true
    };

    for (index_usize, instruction) in code.iter().enumerate() {
        let index = index_usize as u32;
        let opcode = instruction.bits(0, 12);
        if opcode == 0x947 && instruction.bits(32, 2) == 2 {
            continue;
        }
        if opcode == 0x944 || opcode == 0x945 || opcode == 0x947 {
            if opcode == 0x944 && index == 0 {
                bounded_control = false;
            }
            let mode = instruction.words[2] & !0x3ffffu32;
            let expected_mode = if opcode == 0x944 { 0x03c0_0000u32 } else { 0x0380_0000u32 };
            if mode != expected_mode && !(opcode == 0x947 && mode == 0x0b80_0000) {
                bounded_control = false;
            }
            let raw = u64::from(instruction.words[1] & if opcode == 0x947 { !3u32 } else { !0u32 })
                | (u64::from(instruction.words[2] & 0x3ffff) << 32);
            let relative = ((raw << 14) as i64) >> 14;
            let target = i64::from(index) * 16 + 16 + relative;
            if target < 0 || target % 16 != 0 || ((target / 16) as usize) >= code.len() {
                bounded_control = false;
            } else {
                let target_idx = (target / 16) as u32;
                direct_targets[index_usize] = target_idx;
                control_entries[target_idx as usize] = true;
                control_edges.push((index, target_idx));
            }
            if opcode == 0x944 && index_usize + 1 < code.len() {
                control_entries[index_usize + 1] = true;
                control_edges.push((index, index + 1));
            }
        } else if (opcode & 0x1ff) >= 0x140
            && (opcode & 0x1ff) <= 0x15f
            && opcode != 0x941
            && opcode != 0x942
            && opcode != 0x948
            && opcode != 0x348
            && opcode != 0x94d
            && opcode != 0x950
            && opcode != 0x95b
            && opcode != 0xf55
            && opcode != 0xf56
        {
            bounded_control = false;
        }
    }

    for index in 1..code.len() {
        if !bounded_control {
            break;
        }
        if code[index].bits(0, 12) != 0x944 {
            continue;
        }
        if code[index].words[0] != 0x7944 {
            bounded_control = false;
            break;
        }
        let mut overwritten = [false; 256];
        let mut setup = index;
        for prior in (0..index).rev() {
            let instruction = &code[prior];
            let destination = instruction.bits(16, 8);
            if (instruction.words[0] & !0x00ff_0000u32) == 0x0000_7802
                && instruction.words[1] == ((index as u32) + 1) * 16
                && instruction.words[2] == 0xf00
                && (instruction.words[3] & 0xc000_01ff) == 0
                && ordinary_operands(instruction)
                && destination < 246
                && !overwritten[destination as usize]
            {
                bounded_links[index] = destination;
                setup = prior;
                break;
            }
            let Some(count) = write_count(instruction) else {
                break;
            };
            if !ordinary_operands(instruction) || destination + count > 255 {
                break;
            }
            for component in 0..count {
                overwritten[(destination + component) as usize] = true;
            }
        }
        if bounded_links[index] == u32::MAX {
            bounded_control = false;
            break;
        }
        if control_entries[(setup + 1)..=index].iter().any(|&e| e) {
            bounded_control = false;
        }
    }

    for index in 0..code.len() {
        if !bounded_control {
            break;
        }
        if code[index].bits(0, 12) != 0x944 {
            continue;
        }
        let link = bounded_links[index];
        let target = direct_targets[index];
        if target == 0 {
            bounded_control = false;
            break;
        }
        let previous = &code[(target - 1) as usize];
        let previous_opcode = previous.bits(0, 12);
        if previous.bits(12, 4) != 7
            || previous.bits(87, 4) != 7
            || (previous_opcode != 0x947 && previous_opcode != 0x94d && previous_opcode != 0x950)
        {
            bounded_control = false;
            break;
        }
        for &(source, destination) in &control_edges {
            if destination == target && code[source as usize].bits(0, 12) != 0x944 {
                bounded_control = false;
            }
        }
        let mut aliases = [false; 256];
        aliases[link as usize] = true;
        let mut returned = false;
        for pc in (target as usize)..code.len() {
            let instruction = &code[pc];
            if pc != target as usize && control_entries[pc] {
                break;
            }
            if instruction.bits(0, 12) == 0x950 {
                let raw = u64::from(instruction.words[1])
                    | (u64::from(instruction.words[2] & 0x3ffff) << 32);
                let relative = ((raw << 14) as i64) >> 14;
                returned = (instruction.words[0] & 0x00ff_ffff) == 0x0000_7950
                    && (instruction.words[2] & !0x3ffffu32) == 0x03c0_0000
                    && (instruction.words[3] & 0xc000_01ff) == 0
                    && (pc as i64) * 16 + 16 + relative == 0
                    && aliases[instruction.bits(24, 8) as usize];
                if returned {
                    checked_returns[pc] = true;
                }
                break;
            }
            let Some(count) = write_count(instruction) else {
                break;
            };
            let destination = instruction.bits(16, 8);
            if !ordinary_operands(instruction)
                || destination + count > 255
                || (count != 0 && destination <= link && link < destination + count)
            {
                break;
            }
            let mut copy = false;
            if instruction.bits(12, 4) == 7 {
                if (instruction.words[0] & 0xff00_ffff) == 0x0000_7202
                    && instruction.words[1] < 256
                    && instruction.words[2] == 0xf00
                {
                    copy = aliases[instruction.words[1] as usize];
                }
                if (instruction.words[0] & 0xff00_ffff) == 0xff00_7224
                    && instruction.words[1] == 0xff
                    && (instruction.words[2] & !0xffu32) == 0x078e_0000
                {
                    copy = aliases[instruction.bits(64, 8) as usize];
                }
            }
            for component in 0..count {
                aliases[(destination + component) as usize] = component == 0 && copy;
            }
        }
        if !returned {
            bounded_control = false;
        }
    }

    if bounded_control {
        for index in 0..code.len() {
            if code[index].bits(0, 12) == 0x950 && !checked_returns[index] {
                bounded_control = false;
                break;
            }
        }
    }

    if bounded_control {
        for index in 0..code.len() {
            let instruction = &code[index];
            let target = direct_targets[index];
            if instruction.bits(0, 12) != 0x947
                || instruction.bits(12, 4) != 7
                || instruction.bits(32, 2) == 2
                || instruction.bits(16, 8) != 0
                || instruction.bits(87, 4) != 7
                || target <= index as u32
                || target == u32::MAX
                || (instruction.words[3] & 0xc000_01ff) != 0
                || (if instruction.bits(91, 1) != 0 {
                    instruction.bits(24, 8) >= 64
                } else {
                    instruction.bits(24, 8) != 0
                })
            {
                continue;
            }
            let skipped_call =
                code[(index + 1)..(target as usize)].iter().any(|insn| insn.bits(0, 12) == 0x944);
            if !skipped_call {
                continue;
            }
            let mut entered = false;
            let idx_u32 = index as u32;
            for &(source, destination) in &control_edges {
                entered |= idx_u32 < destination
                    && destination < target
                    && !(idx_u32 < source && source < target);
            }
            if !entered {
                for dead in &mut dead_instructions[(index + 1)..(target as usize)] {
                    *dead = true;
                }
            }
        }
    }

    for (index_usize, &orig_insn) in code.iter().enumerate() {
        let index = index_usize as u32;
        let mut insn = orig_insn;
        result.source_instruction_offsets.push(result.instructions.len() as u32);
        if dead_instructions[index_usize] {
            continue;
        }
        if let Some(ref env) = geometry_exit
            && (index < GEOMETRY_EXIT_SETUP_INSTRUCTIONS
                || index * (std::mem::size_of::<Instruction>() as u32)
                    == env.handler + (std::mem::size_of::<Instruction>() as u32))
        {
            continue;
        }
        let mut opcode = insn.bits(0, 12);
        if insn.bits(12, 4) == 15 {
            // @!PT: never executes (compiler padding).
            continue;
        }
        let after_unconditional_backward_branch = previous_unconditional_backward_branch;
        previous_unconditional_backward_branch = false;
        let mut active_link: Option<u32> = None;
        let mut active_entry: u32 = 0;
        if main_exited
            && geometry_exit
                .as_ref()
                .is_none_or(|env| index * (std::mem::size_of::<Instruction>() as u32) < env.handler)
        {
            for call in 0..call_targets.len() {
                if call_targets[call] <= index && call_targets[call] >= active_entry {
                    active_entry = call_targets[call];
                    active_link = Some(call_links[call]);
                }
            }
            // RET, BRA, NOP and ISETP/FSETP (predicate outputs) have no destination GPR; bits 16..23
            // are not a write to R0. IMAD.WIDE writes a register pair.
            let no_destination = opcode == 0x950
                || opcode == 0x947
                || opcode == 0x918
                || (opcode & 0x1ff) == 0x00c
                || (opcode & 0x1ff) == 0x00b;
            let written = write_count(&insn).unwrap_or(1);
            if let Some(link) = active_link
                && !no_destination
                && insn.bits(16, 8) <= link
                && link < insn.bits(16, 8) + written
            {
                return fail_program(result, index, "native callee overwrites link register");
            }
        }

        let mut pressure = RegisterPressure::new(insn);
        let mut requires_shadow = false;
        let shadow_limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
        for bit in [16u32, 24, 32, 64] {
            if opcode == 0x81c
                || opcode == 0x918
                || opcode == 0x941
                || opcode == 0x942
                || opcode == 0x945
                || opcode == 0x947
                || opcode == 0x948
                || opcode == 0x348
                || opcode == 0x94d
                || opcode == 0xf55
                || opcode == 0xf56
            {
                break;
            }
            // Bits 32-39 name a register in register forms and in these opcodes: TEX/TLD, TXD's
            // gradients, and the data operand of stores, ISBEWR (0x927), global atomic (0x9a8),
            // RED (0x98e) and SURED (0x59f), all listed with operand 32 in RegisterPressure.
            if bit == 32
                && insn.bits(9, 3) != 1
                && opcode != 0xb60
                && opcode != 0xf60
                && opcode != 0xb66
                && opcode != 0xb6c
                && opcode != 0xf6c
                && opcode != 0x986
                && opcode != 0x987
                && opcode != 0xf66
                && opcode != 0x988
                && opcode != 0x927
                && opcode != 0x9a8
                && opcode != 0x98e
                && opcode != 0x59f
                && opcode != 0x38d
            {
                continue;
            }
            // Uniform comparisons keep the low-word predicate at bits 68-71 in the EX form.
            if bit == 64 && (opcode == 0x28c || opcode == 0x88c) {
                continue;
            }
            let reg = insn.bits(bit, 8);
            if reg >= shadow_limit && reg < 255 {
                requires_shadow = true;
            }
        }
        if requires_shadow {
            if uses_uniform_bank && (high_uniform_base & 3) != 0 {
                // Shadowing works in aligned groups of four: lower again with the high uniform
                // base rounded down to a multiple of four (lower_to_maxwell retries).
                result.high_uniform_registers =
                    result.high_uniform_registers.max((high_uniforms + 3) & !3u32);
            }
            if !uses_uniform_bank || (high_uniform_base & 3) != 0 {
                return fail_program(
                    result,
                    index,
                    "native program uses lowering scratch registers",
                );
            }
            pressure = prepare_register_pressure(&insn, high_uniform_base);
            if !pressure.valid {
                return fail_program(result, index, "native register shadowing mode");
            }
            insn = pressure.instruction;
            result.instructions.extend_from_slice(&pressure.prefix);
        }

        let instruction_start = result.instructions.len();
        let relocation_start = relocations.len();

        let mut ctx = LoweringCtx {
            result: &mut result,
            insn,
            predicate: 0,
            dest: 0,
            high_uniforms,
            high_uniform_base,
            operand_error: "",
        };

        let mut rewritten_uniform = false;
        let mut uniform_guard = false;
        // ULOP3's UPn output: computed in P(6-n), then merged into R239.
        let mut uniform_output: u32 = 7;
        if opcode == 0x2a4
            || opcode == 0x4a4
            || opcode == 0x8a4
            || opcode == 0x891
            || opcode == 0x890
            || opcode == 0x290
            || opcode == 0x292
            || opcode == 0x892
            || opcode == 0x291
            || opcode == 0x896
            || opcode == 0x8a5
        {
            if ctx.insn.bits(12, 4) != 7 && opcode != 0x292 && opcode != 0x892 {
                let guarded_add = (opcode == 0x290 || opcode == 0x890)
                    && ctx.insn.bits(74, 1) == 0
                    && ctx.insn.bits(81, 6) == 0x3f
                    && ctx.insn.bits(77, 4) == 15
                    && ctx.insn.bits(87, 4) == 15;
                let guarded_lea = (opcode == 0x291 || opcode == 0x891)
                    && ctx.insn.bits(74, 1) == 0
                    && ctx.insn.bits(80, 1) == 0
                    && ctx.insn.bits(81, 3) == 7;
                let guarded_multiply =
                    opcode == 0x2a4 && (ctx.insn.words[2] & !0x0800_02ffu32) == 0x078e_0000;
                // A register ULEA with a carry out in another UPn than its guard saves the
                // carry's guest P(6-n) in R252.
                let guarded_lea_carry = opcode == 0x291
                    && ctx.insn.bits(74, 1) == 0
                    && ctx.insn.bits(80, 1) == 0
                    && ctx.insn.bits(81, 3) != 7
                    && ctx.insn.bits(12, 3) != ctx.insn.bits(81, 3);
                // So does the UIADD3.X that adds that carry into the high word.
                let guarded_extended_add =
                    opcode == 0x290 && ctx.insn.bits(74, 1) != 0 && ctx.insn.bits(81, 6) == 0x3f;
                if !guarded_add
                    && !guarded_lea
                    && !guarded_lea_carry
                    && !guarded_extended_add
                    && !guarded_multiply
                {
                    return fail_program(result, index, "native uniform arithmetic predication");
                }
            }
            uniform_guard = ctx.insn.bits(12, 4) != 7;
            rewritten_uniform = true;
            let dst = ctx.uniform_register(ctx.insn.bits(16, 8));
            let a = ctx.uniform_register(ctx.insn.bits(24, 8));
            let c = ctx.uniform_register(ctx.insn.bits(64, 8));
            if dst == u32::MAX || a == u32::MAX || c == u32::MAX {
                return fail_program(result, index, "native uniform arithmetic register");
            }
            ctx.insn.words[0] = (ctx.insn.words[0] & 0xffff) | (dst << 16) | (a << 24);
            ctx.insn.words[2] = (ctx.insn.words[2] & !0x0800_00ffu32) | c;
            if opcode == 0x2a4 || opcode == 0x290 || opcode == 0x292 || opcode == 0x291 {
                let b = ctx.uniform_register(ctx.insn.bits(32, 8));
                if b == u32::MAX {
                    return fail_program(
                        result,
                        index,
                        "native uniform arithmetic second register",
                    );
                }
                ctx.insn.words[1] = (ctx.insn.words[1] & !0xffu32) | b;
            }
            if (opcode == 0x292 || opcode == 0x892) && ctx.insn.bits(80, 4) != 0xe {
                if ctx.insn.bits(80, 1) != 0 {
                    return fail_program(result, index, "native uniform logic predicate output");
                }
                uniform_output = ctx.insn.bits(81, 3);
                ctx.insn.words[2] =
                    (ctx.insn.words[2] & !(7u32 << 17)) | ((6 - uniform_output) << 17);
            }
            opcode = match opcode {
                0x2a4 => 0x224,
                0x4a4 => 0x424,
                0x8a4 => 0x824,
                0x891 => 0x811,
                0x890 => 0x810,
                0x292 => 0x212,
                0x892 => 0x812,
                0x291 => 0x211,
                0x896 => 0x816,
                0x8a5 => 0x825,
                _ => 0x210,
            };
        }

        // 0x899 (USHF) lowers to one SHR/SHL, so a uniform guard is swapped in like these.
        let uniform_predication = opcode == 0xabb
            || opcode == 0xab9
            || opcode == 0xc82
            || opcode == 0x882
            || opcode == 0x899
            || opcode == 0x299
            || opcode == 0x499;
        let native_predicate = ctx.insn.bits(12, 4);
        let guarded_uniform = (uniform_predication || uniform_guard) && native_predicate != 7;
        // A uniform guard UPn lives in R239 bit 6-n and is swapped into P(6-n) for the op.
        let guard_slot = 6u32.wrapping_sub(native_predicate & 7);
        ctx.predicate = u64::from(if guarded_uniform {
            (native_predicate & 8) | guard_slot
        } else {
            native_predicate
        }) << 16;
        ctx.dest = u64::from(ctx.insn.bits(16, 8));

        // P(guard slot) while a uniform guard is swapped in; P6 for lowerings that use it as
        // scratch (R2UR, MATCH, HFMA2.RELU).
        let guard_mask = if guard_slot < 7 { 1u32 << guard_slot } else { 0 };
        if guarded_uniform {
            ctx.save_predicate(guard_mask);
            ctx.emit(0x38f0_0000_0007_0000 | (239u64 << 8) | (u64::from(guard_mask) << 20));
        }
        let output_mask = if uniform_output == 7 { 0u32 } else { 1u32 << (6 - uniform_output) };
        if output_mask != 0 {
            // Keep the guest P(6-n) in R254 and start from the current UPn (a false guard keeps it).
            ctx.emit(0x38e8_0000_0007_0000 | 254 | (255u64 << 8) | (u64::from(output_mask) << 20));
            ctx.emit(0x38f0_0000_0007_0000 | (239u64 << 8) | (u64::from(output_mask) << 20));
        }

        let mut early_finish = false;
        let mut case_error: Option<&'static str> = None;

        macro_rules! fail_case {
            ($msg:expr) => {{
                case_error = Some($msg);
            }};
        }

        match opcode {
            0x22b => {
                // DFMA with register operands and no absolute modifiers.
                let a = ctx.insn.bits(24, 8);
                let b = ctx.insn.bits(32, 8);
                let c = ctx.insn.bits(64, 8);
                if (ctx.insn.words[2] & !0xc9ffu32) != 0
                    || (ctx.insn.words[1] & !0x8000_00ffu32) != 0
                    || (ctx.dest & 1) != 0
                    || ctx.dest >= 254
                    || (a & 1) != 0
                    || a >= 254
                    || (b & 1) != 0
                    || b >= 254
                    || (c & 1) != 0
                    || c >= 254
                {
                    fail_case!("native double fused multiply-add mode");
                } else {
                    let w = ctx.base(0x5b70_0000_0000_0000)
                        | (u64::from(a) << 8)
                        | (u64::from(b) << 20)
                        | (u64::from(c) << 39)
                        | (u64::from(ctx.insn.bits(72, 1) ^ ctx.insn.bits(63, 1)) << 48)
                        | (u64::from(ctx.insn.bits(75, 1)) << 49)
                        | (u64::from(ctx.insn.bits(78, 2)) << 50);
                    ctx.emit(w);
                }
            }
            0xa2b | 0x62b => {
                // DFMA with the multiplier or addend in a constant buffer.
                let a = ctx.insn.bits(24, 8);
                let reg = ctx.insn.bits(64, 8);
                if (ctx.insn.words[2] & !0xc9ffu32) != 0
                    || ctx.insn.bits(62, 1) != 0
                    || !ctx.valid_cbuf()
                    || !ctx.insn.bits(38, 16).is_multiple_of(8)
                    || (ctx.dest & 1) != 0
                    || ctx.dest >= 254
                    || (a & 1) != 0
                    || a >= 254
                    || (reg & 1) != 0
                    || reg >= 254
                {
                    fail_case!("native double fused multiply-add mode");
                } else {
                    let constant_multiplier = opcode == 0xa2b;
                    let negate_b = ctx.insn.bits(72, 1)
                        ^ ctx.insn.bits(if constant_multiplier { 63 } else { 75 }, 1);
                    let negate_c = ctx.insn.bits(if constant_multiplier { 75 } else { 63 }, 1);
                    let w = ctx.base(if constant_multiplier {
                        0x4b70_0000_0000_0000
                    } else {
                        0x5370_0000_0000_0000
                    }) | (u64::from(a) << 8)
                        | ctx.cbuf()
                        | (u64::from(reg) << 39)
                        | (u64::from(negate_b) << 48)
                        | (u64::from(negate_c) << 49)
                        | (u64::from(ctx.insn.bits(78, 2)) << 50);
                    ctx.emit(w);
                }
            }
            0x229 | 0x629 => {
                // DADD with a register or constant-buffer second operand.
                let a = ctx.insn.bits(24, 8);
                let b = ctx.insn.bits(64, 8);
                let constant = opcode == 0x629;
                if (ctx.insn.words[2] & !if constant { 0xc300u32 } else { 0xcfffu32 }) != 0
                    || (ctx.dest & 1) != 0
                    || ctx.dest >= 254
                    || (a & 1) != 0
                    || a >= 254
                    || (if constant {
                        !ctx.valid_cbuf() || !ctx.insn.bits(38, 16).is_multiple_of(8)
                    } else {
                        ctx.insn.words[1] != 0 || (b & 1) != 0 || b >= 254
                    })
                {
                    fail_case!("native double add mode");
                } else {
                    let w = ctx.base(if constant {
                        0x4c70_0000_0000_0000
                    } else {
                        0x5c70_0000_0000_0000
                    }) | (u64::from(a) << 8)
                        | (if constant { ctx.cbuf() } else { u64::from(b) << 20 })
                        | (u64::from(ctx.insn.bits(78, 2)) << 39)
                        | (u64::from(ctx.insn.bits(72, 1)) << 48)
                        | (u64::from(ctx.insn.bits(73, 1)) << 46)
                        | (u64::from(ctx.insn.bits(if constant { 63 } else { 75 }, 1)) << 45)
                        | (u64::from(ctx.insn.bits(if constant { 62 } else { 74 }, 1)) << 49);
                    ctx.emit(w);
                }
            }
            0xa28 | 0x228 => {
                // DMUL with a constant-buffer or register operand and no absolute modifiers.
                let a = ctx.insn.bits(24, 8);
                let b = ctx.insn.bits(32, 8);
                let constant = opcode == 0xa28;
                if (ctx.insn.words[2] & !0xc100u32) != 0
                    || ctx.insn.bits(62, 1) != 0
                    || (ctx.dest & 1) != 0
                    || ctx.dest >= 254
                    || (a & 1) != 0
                    || a >= 254
                    || (if constant {
                        !ctx.valid_cbuf() || !ctx.insn.bits(38, 16).is_multiple_of(8)
                    } else {
                        (ctx.insn.words[1] & !0x8000_00ffu32) != 0 || (b & 1) != 0 || b >= 254
                    })
                {
                    fail_case!("native double multiply mode");
                } else {
                    let w = ctx.base(if constant {
                        0x4c80_0000_0000_0000
                    } else {
                        0x5c80_0000_0000_0000
                    }) | (u64::from(a) << 8)
                        | (if constant { ctx.cbuf() } else { u64::from(b) << 20 })
                        | (u64::from(ctx.insn.bits(78, 2)) << 39)
                        | (u64::from(ctx.insn.bits(72, 1) ^ ctx.insn.bits(63, 1)) << 48);
                    ctx.emit(w);
                }
            }
            0x310 => {
                // F2F between F32 and F64; the double operand is an aligned register pair.
                let source = ctx.insn.bits(32, 8);
                let dst_size = ctx.insn.bits(75, 2);
                let src_size = ctx.insn.bits(84, 2);
                let widening = dst_size == 3 && src_size == 2;
                let narrowing = dst_size == 2 && src_size == 3;
                if (!widening && !narrowing)
                    || ctx.insn.bits(24, 8) != 0
                    || (ctx.insn.words[1] & !0xc000_00ffu32) != 0
                    || (ctx.insn.words[2] & !0x0030_d800u32) != 0
                    || (if widening {
                        (ctx.dest & 1) != 0 || ctx.dest >= 254
                    } else {
                        (source & 1) != 0 || source >= 254
                    })
                {
                    fail_case!("native double conversion mode");
                } else {
                    let w = ctx.base(0x5ca8_0000_0000_0000)
                        | (u64::from(dst_size) << 8)
                        | (u64::from(src_size) << 10)
                        | (u64::from(source) << 20)
                        | (u64::from(ctx.insn.bits(62, 1)) << 49)
                        | (u64::from(ctx.insn.bits(63, 1)) << 45)
                        | (u64::from(ctx.insn.bits(78, 2)) << 39);
                    ctx.emit(w);
                }
            }
            0x304 => {
                // F2F.F16.F32 and F2F.F32.F16, scalar round-to-nearest conversions.
                // Bits 75-76 are the destination format (1: F16, 2: F32) and 84-85 the source's;
                // the widening form reads the source's low half, as bits 60-61 stay clear.
                let dst_size = ctx.insn.bits(75, 2);
                let src_size = ctx.insn.bits(84, 2);
                let narrowing = dst_size == 1 && src_size == 2;
                let widening = dst_size == 2 && src_size == 1;
                if (!narrowing && !widening)
                    || ctx.insn.bits(24, 8) != 0
                    || (ctx.insn.words[1] & !0xc000_00ffu32) != 0
                    || (ctx.insn.words[2] & !(0x1800u32 | 0x30_0000u32)) != 0
                {
                    fail_case!("native scalar float conversion mode");
                } else {
                    let w = ctx.base(0x5ca8_0000_0000_0000)
                        | (u64::from(dst_size) << 8)
                        | (u64::from(src_size) << 10)
                        | (u64::from(ctx.insn.bits(32, 8)) << 20)
                        | (u64::from(ctx.insn.bits(62, 1)) << 49)
                        | (u64::from(ctx.insn.bits(63, 1)) << 45);
                    ctx.emit(w);
                }
            }
            0xc3e => {
                let source = ctx.uniform_register(ctx.insn.bits(32, 8));
                if ctx.insn.bits(24, 8) != 255
                    || (ctx.insn.words[1] & !0xffu32) != 0
                    || ctx.insn.words[2] != 0x0800_00ff
                    || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    || source == u32::MAX
                {
                    fail_case!("native uniform float packing mode");
                } else {
                    let w0 = ctx.base(0x5ca8_0000_0000_0000)
                        | (1u64 << 8)
                        | (2u64 << 10)
                        | (u64::from(source) << 20);
                    ctx.emit(w0);
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x5800_0000_0000_0000
                            | predicate
                            | 250
                            | (u64::from(source) << 8)
                            | (u64::from(source) << 20)
                            | (7u64 << 39)
                            | (8u64 << 48),
                    );
                    ctx.mov_imm(251, 0x7e00);
                    ctx.emit(
                        0x5c40_0000_0000_0000
                            | predicate
                            | 250
                            | (250u64 << 8)
                            | (251u64 << 20)
                            | (7u64 << 48),
                    );
                    let w1 = ctx.base(0x5c40_0000_0000_0000)
                        | (ctx.dest << 8)
                        | (250u64 << 20)
                        | (1u64 << 41)
                        | (7u64 << 48);
                    ctx.emit(w1);
                }
            }
            0x23e | 0xa3e => {
                // F2FP.PACK_AB / MERGE_C, round-to-nearest.
                if ctx.insn.bits(62, 2) != 0
                    || ctx.insn.bits(73, 5) != 0
                    || ctx.insn.bits(79, 2) != 0
                    || ctx.insn.bits(81, 10) != 0
                    || ctx.insn.bits(91, 1) != 0
                {
                    fail_case!("native float packing modifiers");
                } else if ctx.insn.bits(72, 1) != 0 {
                    fail_case!("native float packing selector");
                } else {
                    let merge = ctx.insn.bits(78, 1) != 0;
                    let a = ctx.operand(if merge { 2 } else { 0 }, false);
                    let b = ctx.operand(1, false);
                    let predicate = ctx.predicate;
                    // Canonical F2F writes the converted half in its low 16 bits.
                    if merge {
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | 250
                                | (u64::from(a) << 20)
                                | (15u64 << 39),
                        );
                    } else {
                        ctx.emit(
                            0x5ca8_0000_0000_0000
                                | predicate
                                | 250
                                | (1u64 << 8)
                                | (2u64 << 10)
                                | (u64::from(a) << 20),
                        );
                    }
                    ctx.emit(
                        0x5ca8_0000_0000_0000
                            | predicate
                            | 251
                            | (1u64 << 8)
                            | (2u64 << 10)
                            | (u64::from(b) << 20),
                    );
                    let w = ctx.base(0x5c18_0000_0000_0000)
                        | (250u64 << 8)
                        | (251u64 << 20)
                        | (16u64 << 39);
                    ctx.emit(w);
                }
            }
            0x232 | 0x832 | 0xa32 => {
                // HMUL2.
                if ctx.insn.bits(78, 2) != 0
                    || ctx.insn.bits(81, 10) != 0
                    || ctx.insn.bits(91, 1) != 0
                {
                    fail_case!("native half multiply mode");
                } else {
                    let a = ctx.half_source(0);
                    let b = ctx.half_source(1);
                    let precision =
                        if ctx.insn.bits(76, 1) != 0 { 2 } else { ctx.insn.bits(80, 1) };
                    let w = ctx.base(0x5d08_0000_0000_0000)
                        | (u64::from(a.reg) << 8)
                        | (u64::from(b.reg) << 20)
                        | (u64::from(b.swizzle) << 28)
                        | (u64::from(b.absolute) << 30)
                        | (u64::from(a.negate != b.negate) << 31)
                        | (u64::from(ctx.insn.bits(77, 1)) << 32)
                        | (u64::from(precision) << 39)
                        | (u64::from(a.absolute) << 44)
                        | (u64::from(a.swizzle) << 47);
                    ctx.emit(w);
                }
            }
            0x230 | 0x430 | 0x630 => {
                // HADD2.
                if ctx.insn.bits(76, 1) != 0
                    || ctx.insn.bits(79, 1) != 0
                    || ctx.insn.bits(81, 10) != 0
                    || ctx.insn.bits(91, 1) != 0
                {
                    fail_case!("native half add mode");
                } else {
                    let a = ctx.half_source(0);
                    let b = ctx.half_source(if opcode == 0x230 { 1 } else { 2 });
                    if ctx.insn.bits(78, 1) != 0 {
                        if a.reg != 255
                            || !a.negate
                            || a.absolute
                            || a.swizzle != 0
                            || b.swizzle < 2
                            || ctx.insn.bits(77, 1) != 0
                            || ctx.insn.bits(80, 1) != 0
                        {
                            fail_case!("native float-output half add mode");
                        } else {
                            let dest_u32 = ctx.dest as u32;
                            ctx.extract_half(b, 0, dest_u32);
                        }
                    } else {
                        let w = ctx.base(0x5d10_0000_0000_0000)
                            | (u64::from(a.reg) << 8)
                            | (u64::from(b.reg) << 20)
                            | (u64::from(b.swizzle) << 28)
                            | (u64::from(b.absolute) << 30)
                            | (u64::from(b.negate) << 31)
                            | (u64::from(ctx.insn.bits(77, 1)) << 32)
                            | (u64::from(ctx.insn.bits(80, 1)) << 39)
                            | (u64::from(a.negate) << 43)
                            | (u64::from(a.absolute) << 44)
                            | (u64::from(a.swizzle) << 47);
                        ctx.emit(w);
                    }
                }
            }
            0x231 | 0x431 | 0x631 | 0x831 | 0xa31 => {
                // HFMA2.
                let relu = ctx.insn.bits(79, 1) != 0;
                // With .RELU, bits 87-90 are a predicate operand: the clamp applies only where it holds.
                if ctx.insn.bits(78, 1) != 0
                    || ctx.insn.bits(85, 1) != 0
                    || ctx.insn.bits(91, 1) != 0
                    || (if relu { ctx.insn.bits(77, 1) != 0 } else { ctx.insn.bits(87, 4) != 0 })
                {
                    fail_case!("native half fused multiply-add mode");
                } else {
                    if relu && native_predicate != 7 {
                        // Guard the whole expansion before its temporary P6 updates.
                        relocations.push(Relocation {
                            output_index: ctx.result.instructions.len() as u32,
                            target: i64::from(index) + 1,
                            call: false,
                            output_target: u32::MAX,
                        });
                        ctx.emit(
                            0xe240_0000_0000_000f | (u64::from(native_predicate ^ 8u32) << 16),
                        );
                        ctx.predicate = 7u64 << 16;
                    }
                    let mut a = ctx.half_source(0);
                    let mut b = ctx.half_source(1);
                    let c = ctx.half_source(2);
                    let mut ok = true;
                    if ctx.insn.bits(86, 1) != 0 {
                        if b.swizzle != 0 || b.absolute || b.reg >= 250 {
                            fail_case!("native half mixed-sign source mode");
                            ok = false;
                        } else {
                            // H0_NH1 swaps the FP16 halves and negates the new low half.
                            let predicate = ctx.predicate;
                            ctx.emit(
                                0x36f8_0000_0000_0000
                                    | predicate
                                    | 251
                                    | (u64::from(b.reg) << 8)
                                    | (16u64 << 20)
                                    | (u64::from(b.reg) << 39),
                            );
                            ctx.emit(
                                OP_LOP32I
                                    | predicate
                                    | 251
                                    | (251u64 << 8)
                                    | (0x8000u64 << 20)
                                    | (2u64 << 53),
                            );
                            b.reg = 251;
                        }
                    }
                    if ok && (b.absolute || c.absolute || (a.absolute && a.reg >= 248)) {
                        fail_case!("native half fused multiply-add absolute source");
                        ok = false;
                    }
                    if ok {
                        if a.absolute {
                            let mask = if a.swizzle == 1 { 0x7fff_ffffu32 } else { 0x7fff_7fffu32 };
                            let predicate = ctx.predicate;
                            ctx.emit(
                                OP_LOP32I
                                    | predicate
                                    | 250
                                    | (u64::from(a.reg) << 8)
                                    | (u64::from(mask) << 20),
                            );
                            a.reg = 250;
                            a.absolute = false;
                        }
                        let precision =
                            if ctx.insn.bits(76, 1) != 0 { 2 } else { ctx.insn.bits(80, 1) };
                        let dst_reg = if relu { 254u64 } else { ctx.dest };
                        let w = 0x5d00_0000_0000_0000
                            | ctx.predicate
                            | dst_reg
                            | (u64::from(a.reg) << 8)
                            | (u64::from(b.reg) << 20)
                            | (u64::from(b.swizzle) << 28)
                            | (u64::from(c.negate) << 30)
                            | (u64::from(a.negate != b.negate) << 31)
                            | (u64::from(ctx.insn.bits(77, 1)) << 32)
                            | (u64::from(c.swizzle) << 35)
                            | (u64::from(precision) << 37)
                            | (u64::from(c.reg) << 39)
                            | (u64::from(a.swizzle) << 47);
                        ctx.emit(w);
                        if relu {
                            // Ampere's trailing predicate enables ReLU; it is not a predicate output.
                            // Keep the ordinary FMA result when it is false, including negative zero.
                            let relu_predicate = ctx.insn.bits(87, 4);
                            if relu_predicate != 7 {
                                let w_mov = ctx.base(0x5c98_0000_0000_0000)
                                    | (254u64 << 20)
                                    | (15u64 << 39);
                                ctx.emit(w_mov);
                                relocations.push(Relocation {
                                    output_index: ctx.result.instructions.len() as u32,
                                    target: i64::from(index) + 1,
                                    call: false,
                                    output_target: u32::MAX,
                                });
                                ctx.emit(
                                    0xe240_0000_0000_000f
                                        | (u64::from(relu_predicate ^ 8u32) << 16),
                                );
                            }
                            // Clamp the rounded binary16 lanes, preserving positive infinity
                            // and canonicalizing either sign of NaN without saturating to one.
                            ctx.save_predicate(1u32 << 6);
                            for lane in 0..2u32 {
                                ctx.emit(
                                    0x3828_0000_0007_0000
                                        | 251
                                        | (254u64 << 8)
                                        | (u64::from(lane * 16) << 20),
                                );
                                ctx.emit(
                                    (OP_LOP32I | 0x7_0000)
                                        | 251
                                        | (251u64 << 8)
                                        | (0xffffu64 << 20),
                                );
                                ctx.emit(
                                    (OP_LOP32I | 0x7_0000)
                                        | 252
                                        | (251u64 << 8)
                                        | (0x7fffu64 << 20),
                                );
                                ctx.mov_imm(250, 0x7c00);
                                ctx.emit(
                                    0x5b60_0000_0007_0000
                                        | 7
                                        | (6u64 << 3)
                                        | (250u64 << 8)
                                        | (252u64 << 20)
                                        | (7u64 << 39)
                                        | (1u64 << 49),
                                );
                                ctx.emit(
                                    0x3828_0000_0007_0000 | 252 | (251u64 << 8) | (15u64 << 20),
                                );
                                ctx.mov_imm(250, 1);
                                ctx.emit(
                                    0x5c10_0000_0007_0000
                                        | 252
                                        | (252u64 << 8)
                                        | (250u64 << 20)
                                        | (1u64 << 48),
                                );
                                ctx.emit(
                                    0x5c40_0000_0007_0000
                                        | 251
                                        | (251u64 << 8)
                                        | (252u64 << 20)
                                        | (7u64 << 48),
                                );
                                ctx.mov_imm(250, 0x7fff);
                                ctx.emit(
                                    0x5ca0_0000_0007_0000
                                        | 251
                                        | (250u64 << 8)
                                        | (251u64 << 20)
                                        | (6u64 << 39),
                                );
                                if lane == 0 {
                                    let w0 = ctx.base(0x5c98_0000_0000_0000)
                                        | (251u64 << 20)
                                        | (15u64 << 39);
                                    ctx.emit(w0);
                                } else {
                                    ctx.emit(
                                        0x3848_0000_0007_0000 | 251 | (251u64 << 8) | (16u64 << 20),
                                    );
                                    let w1 = ctx.base(0x5c40_0000_0000_0000)
                                        | (ctx.dest << 8)
                                        | (251u64 << 20)
                                        | (1u64 << 41)
                                        | (7u64 << 48);
                                    ctx.emit(w1);
                                }
                            }
                            ctx.restore_predicate(1u32 << 6);
                        }
                    }
                }
            }
            0x233 | 0x433 | 0x633 => {
                // HSET2, packed half comparisons and predicate combination.
                let combine = ctx.insn.bits(69, 2);
                if ctx.insn.bits(64, 5) != 0
                    || combine > 2
                    || ctx.insn.bits(81, 6) != 0
                    || ctx.insn.bits(91, 1) != 0
                    || (opcode == 0x233 && (ctx.insn.words[1] & 0x0fff_ff00) != 0)
                {
                    fail_case!("native packed half comparison mode");
                } else {
                    let a = ctx.half_source(0);
                    let b = ctx.half_source(if opcode == 0x233 { 1 } else { 2 });
                    let w = ctx.base(0x5d18_0000_0000_0000)
                        | (u64::from(a.reg) << 8)
                        | (u64::from(b.reg) << 20)
                        | (u64::from(b.swizzle) << 28)
                        | (u64::from(b.absolute) << 30)
                        | (u64::from(b.negate) << 31)
                        | (u64::from(ctx.insn.bits(76, 4)) << 35)
                        | (u64::from(ctx.insn.bits(87, 4)) << 39)
                        | (u64::from(a.negate) << 43)
                        | (u64::from(a.absolute) << 44)
                        | (u64::from(combine) << 45)
                        | (u64::from(a.swizzle) << 47)
                        | (u64::from(ctx.insn.bits(71, 1)) << 49)
                        | (u64::from(ctx.insn.bits(80, 1)) << 50);
                    ctx.emit(w);
                }
            }
            0x240 | 0x840 => {
                // HMNMX2, exact half promotion for min/max.
                if ctx.insn.bits(76, 11) != 0 || ctx.insn.bits(91, 1) != 0 {
                    fail_case!("native half min/max mode");
                } else {
                    let a = ctx.half_source(0);
                    let b = if opcode == 0x840 {
                        HalfSource { reg: 255, swizzle: 0, absolute: false, negate: false }
                    } else {
                        ctx.half_source(1)
                    };
                    if a.swizzle == 1 || b.swizzle == 1 || (b.reg >= 250 && b.reg != 255) {
                        fail_case!("native half min/max source mode");
                    } else {
                        let predicate = ctx.predicate;
                        for lane in 0..2u32 {
                            ctx.extract_half(a, lane, 250);
                            if opcode == 0x840 {
                                let half = (ctx.insn.words[1] >> (lane * 16)) & 0xffff;
                                ctx.mov_imm(251, half);
                                ctx.extract_half(
                                    HalfSource {
                                        reg: 251,
                                        swizzle: 2,
                                        absolute: false,
                                        negate: false,
                                    },
                                    0,
                                    251,
                                );
                            } else {
                                ctx.extract_half(b, lane, 251);
                            }
                            let target = if lane == 0 { 252u32 } else { 250u32 };
                            ctx.emit(
                                0x5c60_0000_0000_0000
                                    | predicate
                                    | u64::from(target)
                                    | (250u64 << 8)
                                    | (251u64 << 20)
                                    | (u64::from(ctx.insn.bits(87, 3)) << 39)
                                    | (u64::from(ctx.insn.bits(90, 1)) << 42),
                            );
                            ctx.emit(
                                0x5ca8_0000_0000_0000
                                    | predicate
                                    | u64::from(target)
                                    | (1u64 << 8)
                                    | (2u64 << 10)
                                    | (u64::from(target) << 20),
                            );
                        }
                        let w = ctx.base(0x5c18_0000_0000_0000)
                            | (250u64 << 8)
                            | (252u64 << 20)
                            | (16u64 << 39);
                        ctx.emit(w);
                    }
                }
            }
            0xc24 | 0xe24 => {
                // IMAD low word with a uniform multiplier or addend.
                // 0xe24 keeps the uniform addend in bits 32-37; bit 63 negates it ("RZ, RZ, -UR4").
                let negate_c = opcode == 0xe24 && ctx.insn.bits(63, 1) != 0;
                if (ctx.insn.words[2] & !0x0800_02ffu32) != 0x078e_0000
                    || (ctx.insn.words[1] & !(0xffu32 | if negate_c { 0x8000_0000 } else { 0 }))
                        != 0
                {
                    fail_case!("native uniform-addend multiply mode");
                } else {
                    let a = ctx.operand(0, false);
                    let b = ctx.operand(1, false);
                    let mut c = ctx.operand(2, false);
                    if negate_c {
                        let predicate = ctx.predicate;
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 252
                                | (255u64 << 8)
                                | (u64::from(c) << 20)
                                | (1u64 << 48),
                        );
                        c = 252;
                    }
                    ctx.multiply_low(a, b, c, false);
                }
            }
            0x224 => {
                // IMAD register / zero-product move.
                if ctx.insn.bits(24, 8) == 255
                    && ctx.insn.words[1] == 255
                    && ctx.insn.bits(75, 1) != 0
                    && (ctx.insn.words[2] & !0xaffu32) == 0x078e_0000
                {
                    let w = ctx.base(0x5c10_0000_0000_0000)
                        | (255u64 << 8)
                        | (u64::from(ctx.insn.bits(64, 8)) << 20)
                        | (1u64 << 48);
                    ctx.emit(w);
                } else if ctx.insn.bits(24, 8) == 255
                    && ctx.insn.words[1] == 255
                    && (ctx.insn.words[2] & !0xffu32) == 0x078e_0000
                {
                    let w = ctx.base(0x5c98_0000_0000_0000)
                        | (15u64 << 39)
                        | (u64::from(ctx.insn.bits(64, 8)) << 20);
                    ctx.emit(w);
                } else if ctx.insn.bits(24, 8) == 255
                    && ctx.insn.words[1] == 255
                    && (ctx.insn.words[2] & !0x0780_0affu32) == 0x000e_0400
                    && (!rewritten_uniform || ctx.insn.bits(87, 3) == 7)
                {
                    // IMAD.X RZ, RZ, c, Pn: the high word of a 64-bit add (bit 75 inverts c).
                    let mut c = ctx.insn.bits(64, 8);
                    let predicate = ctx.predicate;
                    ctx.mov_imm(250, 1);
                    ctx.emit(
                        0x5ca0_0000_0000_0000
                            | predicate
                            | 250
                            | (250u64 << 8)
                            | (255u64 << 20)
                            | (u64::from(ctx.insn.bits(87, 3)) << 39)
                            | (u64::from(ctx.insn.bits(90, 1)) << 42),
                    );
                    if ctx.insn.bits(75, 1) != 0 {
                        ctx.emit(
                            OP_LOP32I
                                | predicate
                                | 251
                                | (u64::from(c) << 8)
                                | (0xffff_ffffu64 << 20)
                                | (2u64 << 53),
                        );
                        c = 251;
                    }
                    let w = ctx.base(0x5c10_0000_0000_0000) | (u64::from(c) << 8) | (250u64 << 20);
                    ctx.emit(w);
                } else if (ctx.insn.words[2] & !0xaffu32) != 0x078e_0000
                    || (ctx.insn.words[1] & !0xffu32) != 0
                {
                    fail_case!("native integer register multiply mode");
                } else {
                    // Bit 75 negates the addend, as in the immediate form (0x824).
                    let mut c = ctx.insn.bits(64, 8);
                    if ctx.insn.bits(75, 1) != 0 && c != 255 {
                        let predicate = ctx.predicate;
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 252
                                | (255u64 << 8)
                                | (u64::from(c) << 20)
                                | (1u64 << 48),
                        );
                        c = 252;
                    }
                    let a = ctx.insn.bits(24, 8);
                    let b = ctx.insn.bits(32, 8);
                    ctx.multiply_low(a, b, c, false);
                }
            }
            0x2a5 => {
                // UIMAD.WIDE.U32 UR(d):UR(d+1) = URa * URb + URc:UR(c+1).
                let a = ctx.uniform_register(ctx.insn.bits(24, 8));
                let b = ctx.uniform_register(ctx.insn.bits(32, 8));
                let c = ctx.insn.bits(64, 8);
                let c_low = ctx.uniform_register(c);
                let c_high = if c == 63 { 255u32 } else { ctx.uniform_register(c + 1) };
                let d_raw = ctx.insn.bits(16, 8);
                let d_low = ctx.uniform_register(d_raw);
                let d_high = ctx.uniform_register(d_raw + 1);
                if native_predicate != 7
                    || (ctx.insn.words[1] & !0xffu32) != 0
                    || (ctx.insn.words[2] & !0xffu32) != 0x0f8e_0000
                    || (d_raw & 1) != 0
                    || (c != 63 && (c & 1) != 0)
                    || a == u32::MAX
                    || b == u32::MAX
                    || c_low == u32::MAX
                    || c_high == u32::MAX
                    || d_low == u32::MAX
                    || d_high == u32::MAX
                    || d_low == 255
                {
                    fail_case!("native uniform wide multiply mode");
                } else {
                    // High word in R253 (base-2^16 long multiplication, as IMAD.HI), low word in R250.
                    ctx.xmad(250, a, b, 255, false, false, 0, false);
                    ctx.xmad(251, a, b, 250, true, false, 2, false);
                    ctx.xmad(250, a, b, 251, false, true, 1, false);
                    ctx.xmad(252, a, b, 251, true, true, 2, false);
                    ctx.emit(0x3828_0000_0007_0000 | 250 | (250u64 << 8) | (16u64 << 20));
                    ctx.emit(0x5c10_0000_0007_0000 | 253 | (250u64 << 8) | (252u64 << 20));
                    ctx.xmad(250, a, b, 255, false, false, 0, false);
                    ctx.xmad(251, a, b, 255, true, false, 0, false);
                    ctx.xmad(251, a, b, 251, false, true, 0, false);
                    ctx.emit(
                        0x5c18_0000_0007_0000
                            | 250
                            | (251u64 << 8)
                            | (250u64 << 20)
                            | (16u64 << 39),
                    );
                    ctx.emit(
                        0x5c10_0000_0007_0000
                            | 250
                            | (250u64 << 8)
                            | (u64::from(c_low) << 20)
                            | (1u64 << 47),
                    );
                    ctx.emit(
                        0x5c10_0000_0007_0000
                            | u64::from(d_high)
                            | (253u64 << 8)
                            | (u64::from(c_high) << 20)
                            | (1u64 << 43),
                    );
                    ctx.emit(
                        0x5c10_0000_0007_0000 | u64::from(d_low) | (250u64 << 8) | (255u64 << 20),
                    );
                }
            }
            0x226 => {
                // IDP.2A.LO.U16.U8: a.lo16 * b.byte0 + a.hi16 * b.byte1 + c.
                if (ctx.insn.words[2] & !0xffu32) != 0x1000 || (ctx.insn.words[1] & !0xffu32) != 0 {
                    fail_case!("native packed dot-product mode");
                } else {
                    let a = ctx.insn.bits(24, 8);
                    let b = ctx.insn.bits(32, 8);
                    let c = ctx.insn.bits(64, 8);
                    let predicate = ctx.predicate;
                    for component in 0..2u32 {
                        ctx.emit(
                            0x3828_0000_0000_0000
                                | predicate
                                | u64::from(250 + component)
                                | (u64::from(b) << 8)
                                | (u64::from(component * 8) << 20),
                        );
                        ctx.emit(
                            OP_LOP32I
                                | predicate
                                | u64::from(250 + component)
                                | (u64::from(250 + component) << 8)
                                | (0xffu64 << 20),
                        );
                    }
                    ctx.xmad(252, a, 250, c, false, false, 0, false);
                    let dest_u32 = ctx.dest as u32;
                    ctx.xmad(dest_u32, a, 251, 252, true, false, 0, false);
                }
            }
            0x225 | 0x227 | 0x625 | 0x825 | 0x827 | 0xa27 => {
                // IMAD.HI Rd / IMAD.WIDE Rd:Rd+1 = a * b + c:c+1 (.U32 or signed, bit 73), with
                // an optional carry-out (bits 81-83). b is a register, an immediate (0x8xx), or a
                // cbuf (0xa27); 0x625 takes b from bits 64-71 and adds a cbuf pair.
                let wide = opcode == 0x225 || opcode == 0x625 || opcode == 0x825;
                let immediate = opcode == 0x825 || opcode == 0x827;
                let signed_product = ctx.insn.bits(73, 1) != 0;
                let c = if opcode == 0x625 { 255u32 } else { ctx.insn.bits(64, 8) };
                let carry_output = ctx.insn.bits(81, 3);
                if (ctx.insn.words[2] & !0x000e_02ffu32) != 0x0780_0000
                    || ((opcode == 0x225 || opcode == 0x227) && (ctx.insn.words[1] & !0xffu32) != 0)
                    || ((opcode == 0xa27 || opcode == 0x625)
                        && (!ctx.valid_cbuf() || ctx.insn.bits(62, 2) != 0))
                    || (opcode == 0x625 && ctx.insn.bits(38, 16) > 0xfff8)
                    || (c != 255 && (c & 1) != 0)
                    || (wide && (ctx.dest == 255 || (ctx.dest & 1) != 0))
                    || (signed_product && carry_output != 7)
                {
                    fail_case!("native high multiply mode");
                } else {
                    let a = ctx.insn.bits(24, 8);
                    let b = if immediate {
                        ctx.insn.words[1]
                    } else if opcode == 0xa27 {
                        254u32
                    } else {
                        ctx.insn.bits(if opcode == 0x625 { 64 } else { 32 }, 8)
                    };
                    let predicate = ctx.predicate;
                    if opcode == 0xa27 {
                        let cbuf = ctx.cbuf();
                        ctx.emit(0x4c98_0000_0000_0000 | predicate | 254 | (15u64 << 39) | cbuf);
                    }
                    if signed_product {
                        // The signed high word is the unsigned one minus
                        // (a < 0 ? b : 0) + (b < 0 ? a : 0), held in R253.
                        let b_register = if immediate { 254u32 } else { b };
                        if immediate {
                            ctx.mov_imm(254, b);
                        }
                        ctx.emit(
                            0x3828_0000_0000_0000
                                | predicate
                                | 253
                                | (u64::from(a) << 8)
                                | (31u64 << 20)
                                | (1u64 << 48),
                        );
                        ctx.emit(
                            0x5c40_0000_0000_0000
                                | predicate
                                | 253
                                | (253u64 << 8)
                                | (u64::from(b_register) << 20)
                                | (7u64 << 48),
                        );
                        ctx.emit(
                            0x3828_0000_0000_0000
                                | predicate
                                | 252
                                | (u64::from(b_register) << 8)
                                | (31u64 << 20)
                                | (1u64 << 48),
                        );
                        ctx.emit(
                            0x5c40_0000_0000_0000
                                | predicate
                                | 252
                                | (252u64 << 8)
                                | (u64::from(a) << 20)
                                | (7u64 << 48),
                        );
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 253
                                | (253u64 << 8)
                                | (252u64 << 20),
                        );
                    }
                    // Base-2^16 long multiplication. Each intermediate sum fits U32.
                    ctx.xmad(250, a, b, 255, false, false, 0, immediate);
                    ctx.xmad(251, a, b, 250, true, false, 2, immediate);
                    ctx.xmad(250, a, b, 251, false, true, 1, immediate);
                    ctx.xmad(252, a, b, 251, true, true, 2, immediate);
                    ctx.emit(
                        0x3828_0000_0000_0000 | predicate | 250 | (250u64 << 8) | (16u64 << 20),
                    );
                    if signed_product {
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 250
                                | (250u64 << 8)
                                | (253u64 << 20)
                                | (1u64 << 48),
                        );
                    }
                    if !wide && c == 255 && carry_output == 7 {
                        let w = ctx.base(0x5c10_0000_0000_0000) | (250u64 << 8) | (252u64 << 20);
                        ctx.emit(w);
                    } else {
                        // High word in R253 and low word in R250 (as UIMAD.WIDE.U32), then c:c+1 is added.
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 253
                                | (250u64 << 8)
                                | (252u64 << 20),
                        );
                        ctx.xmad(250, a, b, 255, false, false, 0, immediate);
                        ctx.xmad(251, a, b, 255, true, false, 0, immediate);
                        ctx.xmad(251, a, b, 251, false, true, 0, immediate);
                        ctx.emit(
                            0x5c18_0000_0000_0000
                                | predicate
                                | 250
                                | (251u64 << 8)
                                | (250u64 << 20)
                                | (16u64 << 39),
                        );
                        let mut c_low = c;
                        let mut c_high = if c == 255 { 255u32 } else { c + 1 };
                        if opcode == 0x625 {
                            let cbuf = ctx.cbuf();
                            ctx.emit(
                                0x4c98_0000_0000_0000 | predicate | 252 | (15u64 << 39) | cbuf,
                            );
                            ctx.emit(
                                0x4c98_0000_0000_0000
                                    | predicate
                                    | 254
                                    | (15u64 << 39)
                                    | (cbuf + (1u64 << 20)),
                            );
                            c_low = 252;
                            c_high = 254;
                        }
                        let high = if wide { (ctx.dest as u32) + 1 } else { ctx.dest as u32 };
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 250
                                | (250u64 << 8)
                                | (u64::from(c_low) << 20)
                                | (1u64 << 47),
                        );
                        if carry_output == 7 {
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | u64::from(high)
                                    | (253u64 << 8)
                                    | (u64::from(c_high) << 20)
                                    | (1u64 << 43),
                            );
                            if wide {
                                let w = ctx.base(0x5c10_0000_0000_0000)
                                    | (250u64 << 8)
                                    | (255u64 << 20);
                                ctx.emit(w);
                            }
                        } else {
                            // Maxwell IADD has no .X with .CC: R251 takes the low carry,
                            // R254 counts the high word's.
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 251
                                    | (255u64 << 8)
                                    | (255u64 << 20)
                                    | (1u64 << 43),
                            );
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 253
                                    | (253u64 << 8)
                                    | (u64::from(c_high) << 20)
                                    | (1u64 << 47),
                            );
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 254
                                    | (255u64 << 8)
                                    | (255u64 << 20)
                                    | (1u64 << 43),
                            );
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 253
                                    | (253u64 << 8)
                                    | (251u64 << 20)
                                    | (1u64 << 47),
                            );
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 254
                                    | (254u64 << 8)
                                    | (255u64 << 20)
                                    | (1u64 << 43),
                            );
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | u64::from(high)
                                    | (253u64 << 20)
                                    | (15u64 << 39),
                            );
                            if wide {
                                let w = ctx.base(0x5c98_0000_0000_0000)
                                    | (250u64 << 20)
                                    | (15u64 << 39);
                                ctx.emit(w);
                            }
                            ctx.emit(
                                0x5b60_0000_0000_0000
                                    | predicate
                                    | 7
                                    | (u64::from(carry_output) << 3)
                                    | (254u64 << 8)
                                    | (255u64 << 20)
                                    | (7u64 << 39)
                                    | (5u64 << 49),
                            );
                        }
                    }
                }
            }
            0x95c => {
                let byte_offset = index * (std::mem::size_of::<Instruction>() as u32);
                if ctx.insn.words[0] != 0x795c
                    || ctx.insn.words[1] != 4
                    || ctx.insn.words[2] != 0x0030_0000
                    || !verified_traps.contains(&byte_offset)
                {
                    fail_case!("native runtime breakpoint/trap");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(0x50b0_0000_0000_0f00 | predicate);
                }
            }
            0xa24 => {
                // IMAD, constant-buffer multiplier.
                if (ctx.insn.words[2] & !0x0800_02ffu32) != 0x078e_0000 || ctx.insn.bits(62, 2) != 0
                {
                    fail_case!("native integer constant-buffer multiply mode");
                } else {
                    let b = ctx.materialize(2, 255, 252, false, false);
                    let a = ctx.insn.bits(24, 8);
                    let c = ctx.insn.bits(64, 8);
                    ctx.multiply_low(a, b, c, false);
                }
            }
            0x424 | 0x624 => {
                // IMAD.MOV.U32: zero product plus immediate/cbuf.
                if opcode == 0x624
                    && ctx.insn.bits(24, 8) == 255
                    && (ctx.insn.words[2] & !0x0f80_0000u32) == 0x000e_06ff
                {
                    let source = ctx.operand(2, false);
                    let predicate = ctx.predicate;
                    ctx.mov_imm(250, 1);
                    ctx.emit(
                        0x5ca0_0000_0000_0000
                            | predicate
                            | 250
                            | (250u64 << 8)
                            | (255u64 << 20)
                            | (u64::from(ctx.insn.bits(87, 3)) << 39)
                            | (u64::from(ctx.insn.bits(90, 1)) << 42),
                    );
                    let w =
                        ctx.base(0x5c10_0000_0000_0000) | (u64::from(source) << 8) | (250u64 << 20);
                    ctx.emit(w);
                } else {
                    let negated_cbuf_addend = opcode == 0x624 && ctx.insn.bits(63, 1) != 0;
                    let imad_mov_words2 = if opcode == 0x624 {
                        ctx.insn.words[2] & !0x0800_0000u32
                    } else {
                        ctx.insn.words[2]
                    };
                    if ctx.insn.bits(24, 8) != 255
                        || ctx.insn.bits(64, 8) != 255
                        || imad_mov_words2 != 0x078e_00ff
                        || negated_cbuf_addend
                    {
                        // Bit 63 negates the constant buffer addend (bit 62 would be its abs).
                        // A zero product with a negated addend also takes this path: 0 * 0 - c.
                        if (imad_mov_words2 & !0x2ffu32) != 0x078e_0000
                            || (opcode == 0x624 && ctx.insn.bits(62, 1) != 0)
                        {
                            fail_case!("native multiply wide addend mode");
                        } else {
                            let a = ctx.operand(0, false);
                            let b = ctx.operand(1, false);
                            let mut c = ctx.operand(2, false);
                            if negated_cbuf_addend {
                                let predicate = ctx.predicate;
                                ctx.emit(
                                    0x5c10_0000_0000_0000
                                        | predicate
                                        | 252
                                        | (255u64 << 8)
                                        | (u64::from(c) << 20)
                                        | (1u64 << 48),
                                );
                                c = 252;
                            }
                            ctx.multiply_low(a, b, c, false);
                        }
                    } else if opcode == 0x624 {
                        if ctx.insn.bits(62, 2) != 0 {
                            fail_case!("native integer move constant buffer");
                        } else if ctx.insn.bits(91, 1) != 0 {
                            let ur_index = ctx.insn.bits(32, 6);
                            let byte_offset = ctx.insn.bits(38, 16);
                            let target = ctx.dest as u32;
                            if ctx.dest != 255
                                && !ctx.emit_bindless_cbuf(ur_index, byte_offset, target, 4)
                            {
                                fail_case!("native bindless constant buffer address");
                            }
                        } else if !ctx.valid_cbuf() {
                            fail_case!("native integer move constant buffer");
                        } else {
                            let w = ctx.base(0x4c98_0000_0000_0000) | (15u64 << 39) | ctx.cbuf();
                            ctx.emit(w);
                        }
                    } else {
                        let w = ctx.base(OP_MOV32I)
                            | (15u64 << 12)
                            | (u64::from(ctx.insn.words[1]) << 20);
                        ctx.emit(w);
                    }
                }
            }
            0x824 => {
                // Captured low-word IMAD forms; bit 75 negates the addend.
                let negate_c = ctx.insn.bits(75, 1) != 0;
                if ctx.insn.words[1] == 1
                    && (ctx.insn.words[2] & !(0x0780_0800u32 | 0xffu32)) == 0x000e_0600
                {
                    // IMAD.X Rd, Ra, 1, Rc, Pn: Ra + Rc plus carry predicate in bits 87-90 (~Rc with bit 75).
                    let mut c = ctx.insn.bits(64, 8);
                    let predicate = ctx.predicate;
                    ctx.mov_imm(252, 1);
                    ctx.emit(
                        0x5ca0_0000_0000_0000
                            | predicate
                            | 252
                            | (252u64 << 8)
                            | (255u64 << 20)
                            | (u64::from(ctx.insn.bits(87, 3)) << 39)
                            | (u64::from(ctx.insn.bits(90, 1)) << 42),
                    );
                    if negate_c {
                        ctx.emit(
                            OP_LOP32I
                                | predicate
                                | 251
                                | (u64::from(c) << 8)
                                | (0xffff_ffffu64 << 20)
                                | (2u64 << 53),
                        );
                        c = 251;
                    }
                    ctx.emit(
                        0x5c10_0000_0000_0000
                            | predicate
                            | 250
                            | (u64::from(ctx.insn.bits(24, 8)) << 8)
                            | (u64::from(c) << 20),
                    );
                    let w = ctx.base(0x5c10_0000_0000_0000) | (250u64 << 8) | (252u64 << 20);
                    ctx.emit(w);
                } else if ctx.insn.words[1] == 1 && (ctx.insn.words[2] & 0xffff_f700) == 0x078e_0200
                {
                    let w = ctx.base(0x5c10_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.bits(64, 8)) << 20)
                        | (u64::from(negate_c) << 48);
                    ctx.emit(w);
                } else {
                    let multiplier = ctx.insn.words[1];
                    if ctx.insn.bits(64, 8) == 255
                        && !negate_c
                        && multiplier > 1
                        && (multiplier & (multiplier - 1)) == 0
                        && (ctx.insn.words[2] & !0x2ffu32) == 0x078e_0000
                    {
                        // IMAD.SHL by a power of two: one shift (also expected by jump-table
                        // tracking between the clamp and the table load).
                        let mut shift = 0u32;
                        while (1u32 << shift) != multiplier {
                            shift += 1;
                        }
                        let w = ctx.base(0x3848_0000_0000_0000)
                            | (u64::from(ctx.insn.bits(24, 8)) << 8)
                            | (u64::from(shift) << 20);
                        ctx.emit(w);
                    } else if ctx.insn.words[1] != 48 || ctx.insn.words[2] != 0x078e_02ff {
                        if (ctx.insn.words[2] & !0xaffu32) != 0x078e_0000 {
                            fail_case!("native integer multiply mode");
                        } else {
                            let mut c = ctx.insn.bits(64, 8);
                            if negate_c && c != 255 {
                                let predicate = ctx.predicate;
                                ctx.emit(
                                    0x5c10_0000_0000_0000
                                        | predicate
                                        | 252
                                        | (255u64 << 8)
                                        | (u64::from(c) << 20)
                                        | (1u64 << 48),
                                );
                                c = 252;
                            }
                            let a = ctx.insn.bits(24, 8);
                            let imm = ctx.insn.words[1];
                            ctx.multiply_low(a, imm, c, true);
                        }
                    } else {
                        let source = u64::from(ctx.insn.bits(24, 8));
                        let predicate = ctx.predicate;
                        ctx.emit(
                            0x5c18_0000_0000_0000
                                | predicate
                                | 250
                                | (source << 8)
                                | (source << 20)
                                | (1u64 << 39),
                        );
                        let w = ctx.base(0x3848_0000_0000_0000) | (250u64 << 8) | (4u64 << 20);
                        ctx.emit(w);
                    }
                }
            }
            0x806 => {
                // VOTE: register ballot, ordinary predicate input and output.
                if ctx.insn.words[1] != 0
                    || ctx.insn.bits(72, 2) > 2
                    || (ctx.insn.words[2] & !0x078e_0300u32) != 0
                {
                    fail_case!("native vote mode");
                } else {
                    let w = ctx.base(0x50d8_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(87, 4)) << 39)
                        | (u64::from(ctx.insn.bits(81, 3)) << 45)
                        | (u64::from(ctx.insn.bits(72, 2)) << 48);
                    ctx.emit(w);
                }
            }
            0x886 => {
                // VOTEU ballot and independent uniform predicate output.
                let output = ctx.insn.bits(81, 3);
                let target = ctx.insn.bits(16, 8);
                let mapped_target = ctx.uniform_register(target);
                if mapped_target == u32::MAX
                    || ctx.insn.bits(24, 8) != 0
                    || ctx.insn.words[1] != 0
                    || (ctx.insn.words[2] & !0x078e_0300u32) != 0
                    || ctx.insn.bits(72, 2) > 2
                    || native_predicate != 7
                {
                    fail_case!("native uniform vote mode");
                } else {
                    let temporary = if output == 7 { 7 } else { 6 - output };
                    let mask = 1u32 << temporary;
                    if output != 7 {
                        ctx.emit(
                            0x38e8_0000_0007_0000 | 253 | (255u64 << 8) | (u64::from(mask) << 20),
                        );
                    }
                    ctx.emit(
                        0x50d8_0000_0007_0000
                            | u64::from(mapped_target)
                            | (u64::from(ctx.insn.bits(87, 4)) << 39)
                            | (u64::from(temporary) << 45)
                            | (u64::from(ctx.insn.bits(72, 2)) << 48),
                    );
                    if output != 7 {
                        ctx.emit(
                            0x38e8_0000_0007_0000 | 239 | (239u64 << 8) | (u64::from(mask) << 20),
                        );
                        ctx.emit(0x38f0_0000_0007_0000 | (253u64 << 8) | (u64::from(mask) << 20));
                    }
                }
            }
            0x3c2 => {
                // R2UR: broadcast the first lane satisfying the execution predicate.
                let target = ctx.uniform_register(ctx.dest as u32);
                if target == u32::MAX
                    || target == 255
                    || ctx.insn.words[1] != 0
                    || ctx.insn.words[2] != 0x000e_0000
                {
                    fail_case!("native register-to-uniform mode");
                } else {
                    ctx.save_predicate(1u32 << 6);
                    ctx.emit(
                        0x50d8_0000_0007_0000
                            | 250
                            | (u64::from(native_predicate) << 39)
                            | (6u64 << 45)
                            | (1u64 << 48),
                    );
                    ctx.emit(
                        0x5c10_0000_0007_0000 | 251 | (250u64 << 8) | (255u64 << 20) | (1u64 << 49),
                    );
                    ctx.emit(
                        0x5c40_0000_0007_0000 | 250 | (250u64 << 8) | (251u64 << 20) | (7u64 << 48),
                    );
                    ctx.emit(0x5c30_0000_0007_0000 | 250 | (250u64 << 20));
                    ctx.emit(
                        0xef10_0000_0007_0000
                            | 251
                            | (u64::from(ctx.insn.bits(24, 8)) << 8)
                            | (250u64 << 20)
                            | (1u64 << 29)
                            | (31u64 << 34)
                            | (7u64 << 48),
                    );
                    if native_predicate == 7 {
                        // Every lane executing it is in the ballot, so no lane-less fallback can
                        // be taken. Avoid selecting the old value so texture and global memory
                        // tracking does not treat the prior uniform value as a source.
                        ctx.emit(
                            0x5c98_0000_0007_0000
                                | u64::from(target)
                                | (15u64 << 39)
                                | (251u64 << 20),
                        );
                    } else {
                        ctx.emit(
                            0x5ca0_0000_0007_0000
                                | u64::from(target)
                                | (251u64 << 8)
                                | (u64::from(target) << 20)
                                | (6u64 << 39),
                        );
                    }
                    ctx.restore_predicate(1u32 << 6);
                }
            }
            0x81c => {
                // PLOP3.LUT; bit 67 makes the third source a uniform predicate.
                let target = ctx.insn.bits(81, 3);
                let second_target = ctx.insn.bits(84, 3);
                let lut = ctx.insn.bits(64, 3) | (ctx.insn.bits(72, 5) << 3);
                if second_target != 7 {
                    if target == second_target
                        || ctx.insn.bits(24, 8) != 0
                        || ctx.insn.words[1] != 0
                        || ctx.insn.bits(91, 5) != 0
                        || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    {
                        fail_case!("native dual predicate LUT mode");
                    } else {
                        let p0 = ctx.insn.bits(87, 4);
                        let p1 = ctx.insn.bits(77, 4);
                        let p2 = ctx.insn.bits(68, 4);
                        let uniform_c = ctx.insn.bits(67, 1) != 0;
                        let second_lut = ctx.insn.bits(16, 8);
                        ctx.predicate_lut(
                            lut,
                            p0,
                            p1,
                            p2,
                            target,
                            uniform_c,
                            second_target,
                            second_lut,
                        );
                    }
                } else if target == 7
                    || ctx.insn.bits(84, 3) != 7
                    || ctx.insn.bits(16, 8) != 0
                    || ctx.insn.words[1] != 0
                {
                    fail_case!("native predicate LUT mode");
                } else if ctx.insn.bits(67, 1) == 0 && (lut == 0xfe || lut == 0xa8) {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x5090_0000_0000_0000
                            | predicate
                            | (u64::from(target) << 3)
                            | 7
                            | (u64::from(ctx.insn.bits(87, 4)) << 12)
                            | (1u64 << 24)
                            | (u64::from(ctx.insn.bits(77, 4)) << 29)
                            | (u64::from(ctx.insn.bits(68, 4)) << 39)
                            | (u64::from(lut == 0xfe) << 45),
                    );
                } else if ctx.insn.bits(67, 1) == 0
                    && (lut == 0x80
                        || (lut == 8 && ctx.insn.bits(68, 4) == 7 && ctx.insn.bits(77, 4) == 7))
                {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x5090_0000_0000_0000
                            | predicate
                            | (u64::from(target) << 3)
                            | 7
                            | (u64::from(ctx.insn.bits(87, 4) ^ if lut == 8 { 8 } else { 0 })
                                << 12)
                            | (u64::from(ctx.insn.bits(77, 4)) << 29)
                            | (u64::from(ctx.insn.bits(68, 4)) << 39),
                    );
                } else {
                    let p0 = ctx.insn.bits(87, 4);
                    let p1 = ctx.insn.bits(77, 4);
                    let p2 = ctx.insn.bits(68, 4);
                    let uniform_c = ctx.insn.bits(67, 1) != 0;
                    ctx.predicate_lut(lut, p0, p1, p2, target, uniform_c, 7, 0);
                }
            }
            0x89c => {
                // UPLOP3.LUT: load uniform predicates into P0-P6, combine, merge back.
                let target = ctx.insn.bits(81, 3);
                let lut = ctx.insn.bits(64, 3) | (ctx.insn.bits(72, 5) << 3);
                if ctx.insn.bits(84, 3) != 7
                    || ctx.insn.bits(67, 1) != 0
                    || ctx.insn.bits(16, 8) != 0
                    || ctx.insn.words[1] != 0
                {
                    fail_case!("native uniform predicate LUT mode");
                } else if target != 7 {
                    let slot = |operand: u32| -> u32 {
                        if (operand & 7) == 7 {
                            operand
                        } else {
                            (operand & 8) | (6 - (operand & 7))
                        }
                    };
                    // A UPn guard is loaded as well.
                    ctx.predicate = u64::from(slot(native_predicate)) << 16;
                    ctx.emit(0x38e8_0000_0007_0000 | 254 | (255u64 << 8) | (0x7fu64 << 20));
                    ctx.emit(0x38f0_0000_0007_0000 | (239u64 << 8) | (0x7fu64 << 20));
                    let p0 = slot(ctx.insn.bits(87, 4));
                    let p1 = slot(ctx.insn.bits(77, 4));
                    let p2 = slot(ctx.insn.bits(68, 4));
                    ctx.predicate_lut(lut, p0, p1, p2, 6 - target, false, 7, 0);
                    ctx.emit(
                        0x38e8_0000_0007_0000
                            | 239
                            | (239u64 << 8)
                            | (u64::from(1u32 << (6 - target)) << 20),
                    );
                    ctx.emit(0x38f0_0000_0007_0000 | (254u64 << 8) | (0x7fu64 << 20));
                }
            }
            0x883 => {
                // UP2UR UR, UPR, URZ, mask: bit k of the result is UPk (R239 bit 6-k).
                let target = ctx.uniform_register(ctx.insn.bits(16, 8));
                let mask = ctx.insn.words[1];
                if target == u32::MAX
                    || ctx.insn.bits(24, 8) != 63
                    || native_predicate != 7
                    || ctx.insn.words[2] != 0x0800_0000
                    || mask > 0x7f
                {
                    fail_case!("native uniform predicate move mode");
                } else if target != 255 {
                    ctx.mov_imm(target, 0);
                    for k in 0..7u32 {
                        if ((mask >> k) & 1) == 0 {
                            continue;
                        }
                        ctx.emit(
                            0x3800_0000_0007_0000
                                | 250
                                | (239u64 << 8)
                                | (u64::from((6 - k) | (1u32 << 8)) << 20),
                        );
                        ctx.emit(
                            0x36f0_0000_0007_0000
                                | u64::from(target)
                                | (250u64 << 8)
                                | (u64::from(k | (1u32 << 8)) << 20)
                                | (u64::from(target) << 39),
                        );
                    }
                }
            }
            0x882 => {
                // UMOV immediate into any uniform register.
                let target = ctx.uniform_register(ctx.dest as u32);
                if target == u32::MAX || ctx.insn.words[2] != 0 {
                    fail_case!("native uniform immediate move mode");
                } else if target != 255 {
                    let imm = ctx.insn.words[1];
                    ctx.mov_imm(target, imm);
                }
            }
            0xc82 => {
                // UMOV UR, UR (or URZ), including uniform execution predicates.
                let source = if ctx.insn.words[1] < 64 {
                    ctx.uniform_register(ctx.insn.words[1])
                } else {
                    u32::MAX
                };
                let target = ctx.uniform_register(ctx.dest as u32);
                if target == u32::MAX || source == u32::MAX || ctx.insn.words[2] != 0x0800_0000 {
                    fail_case!("native uniform move mode");
                } else if target != 255 {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x5c98_0000_0000_0000
                            | predicate
                            | u64::from(target)
                            | (u64::from(source) << 20)
                            | (15u64 << 39),
                    );
                }
            }
            0xab9 | 0xabb => {
                // ULDC, direct or indexed.
                let uniform_dest = ctx.insn.bits(16, 8);
                let index_reg = ctx.insn.bits(24, 8);
                let width = ctx.insn.bits(73, 3);
                let subword_load = width < 4;
                let offset = ctx.insn.bits(38, 16);
                let alignment = if width < 4 { 1u32 << (width / 2) } else { 4 };
                let target = ctx.uniform_register(uniform_dest);
                if opcode == 0xab9 && ctx.insn.bits(91, 1) != 0 {
                    if target == u32::MAX
                        || target == 255
                        || (width != 4 && width != 5)
                        || (width == 5
                            && ((uniform_dest & 1) != 0
                                || ctx.uniform_register(uniform_dest + 1) != target + 1))
                        || ctx.insn.bits(32, 6) != 0
                        || ctx.insn.bits(62, 2) != 0
                        || (ctx.insn.words[2] & !0xe00u32) != 0x0800_0000
                        || !ctx.emit_bindless_cbuf(index_reg, offset, target, width)
                    {
                        fail_case!("native uniform bindless constant load mode");
                    }
                } else {
                    let index_target =
                        if opcode == 0xabb { ctx.uniform_register(index_reg) } else { 255u32 };
                    if target == u32::MAX
                        || target == 255
                        || (!subword_load && width != 4 && width != 5)
                        || (opcode == 0xab9 && subword_load && offset >= 0x8000)
                        || (width == 5
                            && ((uniform_dest & 1) != 0
                                || ctx.uniform_register(uniform_dest + 1) != target + 1))
                        || ctx.bank() >= 18
                        || ctx.insn.bits(62, 2) != 0
                        || (opcode == 0xab9
                            && (!offset.is_multiple_of(alignment) || !ctx.direct_cbuf_in_table()))
                        || (opcode == 0xabb && !ctx.indexed_cbuf_in_range())
                        || (ctx.insn.words[2] & !0xe00u32)
                            != (if opcode == 0xab9 { 0 } else { 0x0800_0000 })
                        || index_target == u32::MAX
                    {
                        fail_case!("native uniform constant load mode");
                    } else if opcode == 0xab9 && width == 4 {
                        let predicate = ctx.predicate;
                        let cbuf = ctx.cbuf();
                        ctx.emit(
                            0x4c98_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (15u64 << 39)
                                | cbuf,
                        );
                    } else {
                        let predicate = ctx.predicate;
                        let cbuf_off = ctx.cbuf_offset();
                        let bank = ctx.bank();
                        ctx.emit(
                            0xef90_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (u64::from(index_target) << 8)
                                | (u64::from(cbuf_off) << 20)
                                | (u64::from(bank) << 36)
                                | (u64::from(width) << 48),
                        );
                    }
                }
            }
            0x899 => {
                // USHF.L.U32 / USHF.R.U32 / USHF.R.U64; accept a zero word outside the selected half.
                let dst = ctx.insn.bits(16, 8);
                let low = ctx.insn.bits(24, 8);
                let high = ctx.insn.bits(64, 8);
                let dst_reg = ctx.uniform_register(dst);
                let low_reg = ctx.uniform_register(low);
                let high_reg = ctx.uniform_register(high);
                let dst_ok = dst != 63 && dst_reg != u32::MAX;
                let low_ok = low != 63 && low_reg != u32::MAX;
                let high_ok = high != 63 && high_reg != u32::MAX;
                let predicate = ctx.predicate;
                if dst_ok
                    && low_reg != u32::MAX
                    && high_reg != u32::MAX
                    && ctx.insn.words[2] == (0x0800_1200 | high)
                {
                    let imm = ctx.insn.words[1];
                    ctx.mov_imm(252, imm);
                    ctx.right_shift_u64_low(dst_reg, low_reg, high_reg, 252);
                } else if ctx.insn.words[2] == (0x0801_1400 | high)
                    && low == 63
                    && high_ok
                    && dst_ok
                    && ctx.insn.words[1] <= 32
                {
                    ctx.emit(
                        0x3828_0000_0000_0000
                            | predicate
                            | u64::from(dst_reg)
                            | (u64::from(high_reg) << 8)
                            | (u64::from(ctx.insn.words[1]) << 20)
                            | (1u64 << 48),
                    );
                } else {
                    // Logical right shifts of one register (bit 76 right, bit 80 high word,
                    // bits 73-74 U32).
                    let right_low = ctx.insn.words[2] == 0x0800_163f && low_ok;
                    let right_high =
                        ctx.insn.words[2] == (0x0801_1600 | high) && low == 63 && high_ok;
                    if (right_low || right_high) && dst_ok && ctx.insn.words[1] <= 32 {
                        let src = if right_high { high_reg } else { low_reg };
                        ctx.emit(
                            0x3828_0000_0000_0000
                                | predicate
                                | u64::from(dst_reg)
                                | (u64::from(src) << 8)
                                | (u64::from(ctx.insn.words[1]) << 20),
                        );
                    } else if dst_ok
                        && low_ok
                        && high_ok
                        && ctx.insn.words[1] <= 32
                        && (ctx.insn.words[2] == (0x0801_0600 | high)
                            || ctx.insn.words[2] == (0x0801_0200 | high))
                    {
                        // Left funnel of two uniform registers, as SHF.L; U64 shifts through 32
                        // have the same high word.
                        ctx.emit(
                            0x36f8_0000_0000_0000
                                | predicate
                                | u64::from(dst_reg)
                                | (u64::from(low_reg) << 8)
                                | (u64::from(ctx.insn.words[1]) << 20)
                                | (u64::from(high_reg) << 39),
                        );
                    } else {
                        let high_result =
                            ctx.insn.words[2] == (0x0801_0600 | high) && low == 63 && high_ok;
                        let low_result = ctx.insn.words[2] == 0x0800_063f && low_ok;
                        if !dst_ok || ctx.insn.words[1] > 32 || (!high_result && !low_result) {
                            fail_case!("native uniform shift mode");
                        } else {
                            let src = if high_result { high_reg } else { low_reg };
                            ctx.emit(
                                0x3848_0000_0000_0000
                                    | predicate
                                    | u64::from(dst_reg)
                                    | (u64::from(src) << 8)
                                    | (u64::from(ctx.insn.words[1]) << 20),
                            );
                        }
                    }
                }
            }
            0xb82 => {
                // LDC indexed byte offset; bits 78-79 the mode as Maxwell's (2 = IS).
                let width = ctx.insn.bits(73, 3);
                let mode = ctx.insn.bits(78, 2);
                if width > 5
                    || (mode != 0 && mode != 2)
                    || (ctx.insn.words[2] & !0xce00u32) != 0
                    || (ctx.insn.words[1] & 0xf800_003f) != 0
                    || ctx.bank() >= 18
                    || (mode == 0 && !ctx.indexed_cbuf_in_range())
                    || (width == 5 && ((ctx.dest & 1) != 0 || ctx.dest >= 254))
                {
                    fail_case!("native indexed constant load mode");
                } else {
                    let w = ctx.base(0xef90_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.cbuf_offset()) << 20)
                        | (u64::from(ctx.bank()) << 36)
                        | (u64::from(mode) << 44)
                        | (u64::from(width) << 48);
                    ctx.emit(w);
                }
            }
            0xf89 => {
                // SHFL with immediate lane and segmentation/clamp mask, any mode.
                let lane = ctx.insn.bits(53, 5);
                let mask = ctx.insn.bits(40, 13);
                let mode = ctx.insn.bits(58, 2);
                if ctx.insn.words[2] != 0x000e_0000
                    || ctx.insn.bits(32, 8) != 0
                    || ctx.insn.bits(60, 4) != 0
                {
                    fail_case!("native immediate shuffle mode");
                } else {
                    let w = ctx.base(0xef10_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(lane) << 20)
                        | (1u64 << 28)
                        | (1u64 << 29)
                        | (u64::from(mode) << 30)
                        | (u64::from(mask) << 34)
                        | (7u64 << 48);
                    ctx.emit(w);
                }
            }
            0x822 => {
                // FSWZADD: per lane 0 = a+b, 1 = a-b, 2 = b-a, 3 = b (PP/PN/NP/ZP).
                let swizzle = ctx.insn.words[1];
                // Bit 77 is .NDV, ignored by Maxwell FSWZADD: dropped.
                if swizzle > 0xff || (ctx.insn.words[2] & !0x2000u32) > 255 {
                    fail_case!("native swizzled add mode");
                } else {
                    // Maxwell's lane codes 1 and 2 are swapped (1 = b-a, 2 = a-b).
                    let maxwell = ((swizzle & 0x55) << 1) | ((swizzle & 0xaa) >> 1);
                    let w = ctx.base(0x50f8_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.bits(64, 8)) << 20)
                        | (u64::from(maxwell) << 28);
                    ctx.emit(w);
                }
            }
            0x36d | 0xf6c => {
                // TXD.B: Ra holds the handle, x, y and optional layer, as on Maxwell.
                let gpr_handle = opcode == 0x36d;
                let src = ctx.insn.bits(24, 8);
                let derivatives = ctx.insn.bits(32, 8);
                let handle =
                    if gpr_handle { src } else { ctx.uniform_register(ctx.insn.bits(40, 6)) };
                let dimension = ctx.insn.bits(61, 3);
                let second_dest = ctx.insn.bits(64, 8);
                let mask = ctx.insn.bits(72, 4);
                let channels = mask.count_ones();
                let register_limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let valid_handle = if gpr_handle {
                    ctx.insn.bits(40, 21) == (1u32 << 19)
                } else {
                    ctx.insn.bits(46, 15) == 0
                };
                let mode = if gpr_handle { 0x001e_0000u32 } else { 0x081e_0000u32 };
                let dest_u32 = ctx.dest as u32;
                let coord_count = if dimension == 5 { 3u32 } else { 2u32 };
                if (dimension != 1 && dimension != 5)
                    || !valid_handle
                    || (ctx.insn.words[2] & !0x0400_0fffu32) != mode
                    || mask == 0
                    || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    || handle == u32::MAX
                    || handle == 255
                    || src + u32::from(gpr_handle) + coord_count > register_limit
                    || derivatives + 4 > register_limit
                    || dest_u32 + channels.min(2) > register_limit
                    || (channels > 1 && (dest_u32 & 1) != 0)
                    || (if channels > 2 {
                        second_dest != 255
                            && (second_dest + channels - 2 > register_limit
                                || (channels == 4 && (second_dest & 1) != 0)
                                || (second_dest < dest_u32 + 2
                                    && dest_u32 < second_dest + channels - 2))
                    } else {
                        second_dest != 255
                    })
                {
                    fail_case!(if gpr_handle {
                        "native bindless gradient texture mode"
                    } else {
                        "native uniform gradient texture mode"
                    });
                } else {
                    let predicate = ctx.predicate;
                    if !gpr_handle {
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | 248
                                | (15u64 << 39)
                                | (u64::from(handle) << 20),
                        );
                        for i in 0..coord_count {
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | u64::from(249 + i)
                                    | (15u64 << 39)
                                    | (u64::from(src + i) << 20),
                            );
                        }
                    }
                    ctx.emit(
                        0xde40_0000_0000_0000
                            | predicate
                            | 248
                            | (u64::from(if gpr_handle { src } else { 248 }) << 8)
                            | (u64::from(derivatives) << 20)
                            | (u64::from(if dimension == 5 { 3u32 } else { 2u32 }) << 28)
                            | (u64::from(mask) << 31)
                            | (u64::from(ctx.insn.bits(90, 1)) << 49)
                            | (7u64 << 51),
                    );
                    for i in 0..channels {
                        if i >= 2 && second_dest == 255 {
                            break;
                        }
                        let to = if i < 2 { dest_u32 + i } else { second_dest + i - 2 };
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | u64::from(to)
                                | (15u64 << 39)
                                | (u64::from(248 + i) << 20),
                        );
                    }
                }
            }
            0xb6c => {
                // TXD 2D or ARRAY_2D, any channels; the two destination pairs anywhere.
                let binding = ctx.bank();
                let offset = ctx.tex_word_offset();
                let coordinates = ctx.insn.bits(24, 8);
                let derivatives = ctx.insn.bits(32, 8);
                // Ampere dimensions: 1 = 2D, 5 = ARRAY_2D; Maxwell TXD's are 2 and 3.
                let dimension = ctx.insn.bits(61, 3);
                let high = ctx.insn.bits(64, 8);
                let mask = ctx.insn.bits(72, 4);
                let channels = mask.count_ones();
                let dest_u32 = ctx.dest as u32;
                if (ctx.insn.words[2] & !(0xfffu32 | (1u32 << 26))) != 0x001e_0000
                    || mask == 0
                    || ctx.insn.bits(59, 2) != 0
                    || (dimension != 1 && dimension != 5)
                    || binding >= 18
                    || !ctx.tex_word_in_range()
                    || (channels > 1 && (dest_u32 & 1) != 0)
                    || dest_u32 >= 248
                    || (channels <= 2 && high != 255)
                    || (high != 255 && ((channels > 3 && (high & 1) != 0) || high >= 248))
                    || coordinates >= 248
                    || derivatives >= 247
                {
                    fail_case!("native gradient texture mode");
                } else if ctx.result.required_texture_buffer != u32::MAX
                    && ctx.result.required_texture_buffer != binding
                {
                    fail_case!("native texture descriptor buffer conflict");
                } else {
                    ctx.result.required_texture_buffer = binding;
                    // Maxwell writes the channels to consecutive registers: when the second
                    // destination does not follow Rd, write to scratch and move each into place.
                    let consecutive = channels <= 2 || high == dest_u32 + 2;
                    let target = if consecutive { ctx.dest } else { 248u64 };
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0xde00_0000_0000_0000
                            | predicate
                            | target
                            | (u64::from(coordinates) << 8)
                            | (u64::from(derivatives) << 20)
                            | (u64::from(if dimension == 5 { 3u32 } else { 2u32 }) << 28)
                            | (u64::from(mask) << 31)
                            | (u64::from(offset) << 36)
                            | (u64::from(ctx.insn.bits(90, 1)) << 49)
                            | (7u64 << 51),
                    );
                    if !consecutive {
                        for i in 0..channels {
                            if i >= 2 && high == 255 {
                                break;
                            }
                            let to = if i < 2 { dest_u32 + i } else { high + (i - 2) };
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | u64::from(to)
                                    | (15u64 << 39)
                                    | (u64::from(248 + i) << 20),
                            );
                        }
                    }
                }
            }
            0x989 => {
                // SHFL, immediate lane and register clamp/segmentation mask, any mode.
                if (ctx.insn.words[1] & 0xf01f_ffff) != 0
                    || (ctx.insn.words[2] & !0x000e_00ffu32) != 0
                {
                    fail_case!("native register-mask shuffle mode");
                } else {
                    let w = ctx.base(0xef10_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.bits(53, 5)) << 20)
                        | (1u64 << 28)
                        | (u64::from(ctx.insn.bits(58, 2)) << 30)
                        | (u64::from(ctx.insn.bits(64, 8)) << 39)
                        | (u64::from(ctx.insn.bits(81, 3)) << 48);
                    ctx.emit(w);
                }
            }
            0x589 => {
                // SHFL, register lane and immediate clamp/segmentation mask, any mode.
                let lane = ctx.insn.bits(32, 8);
                let limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                if (ctx.insn.words[2] & !0x000e_0000u32) != 0
                    || ctx.insn.bits(53, 5) != 0
                    || ctx.insn.bits(60, 4) != 0
                    || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    || (lane >= limit && lane != 255)
                {
                    fail_case!("native shuffle mode");
                } else {
                    let w = ctx.base(0xef10_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(lane) << 20)
                        | (1u64 << 29)
                        | (u64::from(ctx.insn.bits(58, 2)) << 30)
                        | (u64::from(ctx.insn.bits(40, 13)) << 34)
                        | (u64::from(ctx.insn.bits(81, 3)) << 48);
                    ctx.emit(w);
                }
            }
            0x98e => {
                // RED.E.{ADD..XOR}.STRONG.GPU (op in bits 87-89), register or uniform address.
                let kind = ctx.insn.bits(73, 3);
                let operation = ctx.insn.bits(87, 3);
                let uniform_address = ctx.insn.bits(24, 8) == 255;
                let variable = 0x0380_0e00u32 | if uniform_address { 0x3f } else { 0 };
                let mode = if uniform_address { 0x0c10_e100u32 } else { 0x0010_e100u32 };
                let offset = ((ctx.insn.bits(40, 24) << 8) as i32) >> 8;
                // U64 (2) and S64 (5) take an aligned register pair; F32 (3) only adds.
                let wide = kind == 2 || kind == 5;
                let data = ctx.insn.bits(32, 8);
                if (ctx.insn.words[2] & !variable) != mode
                    || kind == 4
                    || kind > 5
                    || (kind == 3 && operation != 0)
                    || (if wide {
                        (data & 1) != 0 || data >= 250
                    } else {
                        data != 255 && data >= 250
                    })
                {
                    fail_case!("native global reduction mode");
                } else {
                    let address = if uniform_address {
                        ctx.uniform_register(ctx.insn.bits(64, 6))
                    } else {
                        ctx.insn.bits(24, 8)
                    };
                    if address == u32::MAX
                        || (address & 1) != 0
                        || !(-0x8_0000..=0x7_ffff).contains(&offset)
                    {
                        fail_case!("native global reduction address");
                    } else {
                        let predicate = ctx.predicate;
                        ctx.emit(
                            0xebf8_0000_0000_0000
                                | predicate
                                | u64::from(data)
                                | (u64::from(address) << 8)
                                | (u64::from(kind) << 20)
                                | (u64::from(operation) << 23)
                                | (u64::from((offset as u32) & 0xf_ffff) << 28)
                                | (1u64 << 48),
                        );
                    }
                }
            }
            0x2bd => {
                // UFLO.U32, highest set-bit index (.SH, bit 74: shift amount).
                let target = ctx.uniform_register(ctx.dest as u32);
                let source = ctx.uniform_register(ctx.insn.bits(32, 8));
                if ctx.dest == 63
                    || target == u32::MAX
                    || source == u32::MAX
                    || (ctx.insn.words[1] & !0xffu32) != 0
                    || (ctx.insn.words[2] & !0x400u32) != 0x080e_0000
                    || native_predicate != 7
                {
                    fail_case!("native uniform leading bit mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x5c30_0000_0000_0000
                            | predicate
                            | u64::from(target)
                            | (u64::from(source) << 20)
                            | (u64::from(ctx.insn.bits(74, 1)) << 41),
                    );
                }
            }
            0x2be => {
                // UBREV, as a bit-reversing zero shift like BREV.
                let target = ctx.uniform_register(ctx.dest as u32);
                let source = ctx.uniform_register(ctx.insn.bits(32, 8));
                if ctx.dest == 63
                    || target == u32::MAX
                    || source == u32::MAX
                    || (ctx.insn.words[1] & !0xffu32) != 0
                    || ctx.insn.words[2] != 0x0800_0000
                    || native_predicate != 7
                {
                    fail_case!("native uniform bit reverse mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x3828_0000_0000_0000
                            | predicate
                            | u64::from(target)
                            | (u64::from(source) << 8)
                            | (1u64 << 39)
                            | (1u64 << 40),
                    );
                }
            }
            0x2bf => {
                // UPOPC, as POPC of the uniform's register.
                let target = ctx.uniform_register(ctx.dest as u32);
                let source = ctx.uniform_register(ctx.insn.bits(32, 8));
                if ctx.dest == 63
                    || target == u32::MAX
                    || source == u32::MAX
                    || (ctx.insn.words[1] & !0x8000_00ffu32) != 0
                    || ctx.insn.words[2] != 0x0800_0000
                    || native_predicate != 7
                {
                    fail_case!("native uniform population count mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x5c08_0000_0000_0000
                            | predicate
                            | u64::from(target)
                            | (u64::from(source) << 20)
                            | (u64::from(ctx.insn.bits(63, 1)) << 40),
                    );
                }
            }
            0x3a1 => {
                // MATCH.ALL (.U32, or .U64 on bit 73) with only the all-equal predicate retained.
                let source = ctx.insn.bits(24, 8);
                let target = ctx.insn.bits(81, 3);
                let words = if ctx.insn.bits(73, 1) != 0 { 2u32 } else { 1u32 };
                // Scratch predicate saved around the match.
                let scratch = if target == 6 { 5u32 } else { 6u32 };
                if ctx.dest != 255
                    || source >= 254
                    || (words == 2 && (source & 1) != 0)
                    || target == 7
                    || native_predicate != 7
                    || ctx.insn.words[1] != 0
                    || (ctx.insn.words[2] & !0xe0200u32) != 0
                {
                    fail_case!("native warp match mode");
                } else {
                    ctx.save_predicate(1u32 << scratch);
                    // Compare every lane with the lowest active one, then require all to agree.
                    ctx.emit(
                        0x50d8_0000_0007_0000 | 250 | (7u64 << 39) | (7u64 << 45) | (1u64 << 48),
                    );
                    ctx.emit(
                        0x5c10_0000_0007_0000 | 251 | (250u64 << 8) | (255u64 << 20) | (1u64 << 49),
                    );
                    ctx.emit(
                        0x5c40_0000_0007_0000 | 250 | (250u64 << 8) | (251u64 << 20) | (7u64 << 48),
                    );
                    ctx.emit(0x5c30_0000_0007_0000 | 250 | (250u64 << 20));
                    for word in 0..words {
                        ctx.emit(
                            0xef10_0000_0007_0000
                                | u64::from(251 + word)
                                | (u64::from(source + word) << 8)
                                | (250u64 << 20)
                                | (1u64 << 29)
                                | (31u64 << 34)
                                | (7u64 << 48),
                        );
                    }
                    ctx.emit(
                        0x5b60_0000_0007_0000
                            | 7
                            | (u64::from(scratch) << 3)
                            | (u64::from(source) << 8)
                            | (251u64 << 20)
                            | (7u64 << 39)
                            | (2u64 << 49),
                    );
                    if words == 2 {
                        ctx.emit(
                            0x5b60_0000_0007_0000
                                | 7
                                | (u64::from(scratch) << 3)
                                | (u64::from(source + 1) << 8)
                                | (252u64 << 20)
                                | (u64::from(scratch) << 39)
                                | (2u64 << 49),
                        );
                    }
                    ctx.emit(
                        0x50d8_0000_0007_0000
                            | 255
                            | (u64::from(scratch) << 39)
                            | (u64::from(target) << 45),
                    );
                    ctx.restore_predicate(1u32 << scratch);
                }
            }
            0x80d => {
                // CSMTEST: unmodeled shading-mode state test, taken as false.
                // Outputs of PT discard the result.
                let first = ctx.insn.bits(81, 3);
                let second = ctx.insn.bits(84, 3);
                if ctx.insn.bits(87, 4) != 7 || ctx.insn.bits(16, 16) != 0 {
                    fail_case!("native CSM test mode");
                } else {
                    let predicate = ctx.predicate;
                    for target in [first, second] {
                        if target != 7 {
                            ctx.emit(
                                0x5090_0000_0000_0000
                                    | predicate
                                    | (u64::from(target) << 3)
                                    | 7
                                    | (7u64 << 12)
                                    | (1u64 << 15)
                                    | (7u64 << 29)
                                    | (7u64 << 39),
                            );
                        }
                    }
                }
            }
            0x3c4 => {
                // REDUX.SUM (mod 2^32), .MIN/.MAX (unsigned/signed), .AND, .OR, or .XOR over
                // the active lanes.
                let source = ctx.insn.bits(24, 8);
                let target = ctx.uniform_register(ctx.dest as u32);
                let mode = ctx.insn.words[2] & !0x200u32;
                let maximum = mode == 0x14000;
                let minimum = mode == 0x10000;
                let signed_order = ctx.insn.bits(73, 1) != 0;
                // OR and XOR: inactive lanes contribute zero, as for sum. Maxwell LOP: 1=OR, 2=XOR.
                // AND (mode 0) starts from and fills inactive lanes with ~0, as minimum does.
                let bitwise_and = ctx.insn.words[2] == 0;
                let logical = if ctx.insn.words[2] == 0x4000 {
                    1u32
                } else if ctx.insn.words[2] == 0x8000 {
                    2u32
                } else if bitwise_and {
                    3u32
                } else {
                    0u32
                };
                if target == u32::MAX
                    || target == 255
                    || ctx.insn.words[1] != 0
                    || (ctx.insn.words[2] != 0xc000 && !maximum && !minimum && logical == 0)
                    || (signed_order && !maximum && !minimum)
                    || native_predicate != 7
                {
                    fail_case!("native warp sum mode");
                } else {
                    ctx.emit(
                        0x50d8_0000_0007_0000 | 250 | (7u64 << 39) | (7u64 << 45) | (1u64 << 48),
                    );
                    ctx.mov_imm(target, if minimum || bitwise_and { u32::MAX } else { 0 });
                    for lane in 0..32u32 {
                        ctx.emit(
                            0xef10_0000_0007_0000
                                | 251
                                | (u64::from(source) << 8)
                                | (u64::from(lane) << 20)
                                | (1u64 << 28)
                                | (1u64 << 29)
                                | (31u64 << 34)
                                | (7u64 << 48),
                        );
                        if signed_order {
                            ctx.emit(
                                (OP_LOP32I | 0x7_0000)
                                    | 251
                                    | (251u64 << 8)
                                    | (0x8000_0000u64 << 20)
                                    | (2u64 << 53),
                            );
                        }
                        ctx.emit(
                            0x3828_0000_0007_0000 | 252 | (250u64 << 8) | (u64::from(lane) << 20),
                        );
                        ctx.emit((OP_LOP32I | 0x7_0000) | 252 | (252u64 << 8) | (1u64 << 20));
                        ctx.emit(
                            0x5c10_0000_0007_0000
                                | 252
                                | (255u64 << 8)
                                | (252u64 << 20)
                                | (1u64 << 48),
                        );
                        // Inactive lanes: 0, or ~0 for minimum and AND (OR with inverted lane mask).
                        let fill_ones = u64::from(minimum || bitwise_and);
                        ctx.emit(
                            0x5c40_0000_0007_0000
                                | 251
                                | (251u64 << 8)
                                | (252u64 << 20)
                                | (7u64 << 48)
                                | (fill_ones << 40)
                                | (fill_ones << 41),
                        );
                        if minimum {
                            ctx.emit(
                                0x5c20_0000_0007_0000
                                    | u64::from(target)
                                    | (u64::from(target) << 8)
                                    | (251u64 << 20)
                                    | (7u64 << 39),
                            );
                        } else if maximum {
                            ctx.emit(
                                0x5c20_0000_0007_0000
                                    | u64::from(target)
                                    | (u64::from(target) << 8)
                                    | (251u64 << 20)
                                    | (15u64 << 39),
                            );
                        } else if logical != 0 {
                            ctx.emit(
                                0x5c40_0000_0007_0000
                                    | u64::from(target)
                                    | (u64::from(target) << 8)
                                    | (251u64 << 20)
                                    | (u64::from(if bitwise_and { 0 } else { logical }) << 41)
                                    | (7u64 << 48),
                            );
                        } else {
                            ctx.emit(
                                0x5c10_0000_0007_0000
                                    | u64::from(target)
                                    | (u64::from(target) << 8)
                                    | (251u64 << 20),
                            );
                        }
                    }
                    if signed_order {
                        ctx.emit(
                            (OP_LOP32I | 0x7_0000)
                                | u64::from(target)
                                | (u64::from(target) << 8)
                                | (0x8000_0000u64 << 20)
                                | (2u64 << 53),
                        );
                    }
                }
            }
            0xf8c => {
                // ATOMS.POPC.INC.32 with no returned value: one increment per active lane.
                let stride = ctx.insn.bits(78, 2);
                let offset = ctx.insn.bits(40, 24);
                if ctx.dest != 255
                    || (ctx.insn.words[1] & 0xff) != 0
                    || (offset & 3) != 0
                    || (ctx.insn.words[2] & !0xc000u32) != 0x0d00_003f
                {
                    fail_case!("native shared increment mode");
                } else {
                    let predicate = ctx.predicate;
                    let mut address = ctx.insn.bits(24, 8);
                    if stride != 0 && address != 255 {
                        ctx.emit(
                            0x3848_0000_0000_0000
                                | predicate
                                | 251
                                | (u64::from(address) << 8)
                                | (u64::from(stride + 1) << 20),
                        );
                        address = 251;
                    }
                    ctx.mov_imm(250, 1);
                    ctx.emit(
                        0xec00_0000_0000_0000
                            | predicate
                            | 255
                            | (u64::from(address) << 8)
                            | (250u64 << 20)
                            | (u64::from(offset >> 2) << 30),
                    );
                }
            }
            0x38c => {
                // ATOMS (ADD/MIN/MAX/INC/DEC/AND/OR/XOR/EXCH, U32 or S32), aligned byte offset.
                let offset = ctx.insn.bits(40, 24);
                let operation = ctx.insn.bits(87, 4);
                if (ctx.insn.words[2] & !0x0780_0200u32) != 0 || operation > 8 || (offset & 3) != 0
                {
                    fail_case!("native shared atomic mode");
                } else {
                    let w = ctx.base(0xec00_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.bits(32, 8)) << 20)
                        | (u64::from(ctx.insn.bits(73, 1)) << 28)
                        | (u64::from(offset >> 2) << 30)
                        | (u64::from(operation) << 52);
                    ctx.emit(w);
                }
            }
            0x38d => {
                // ATOMS.CAS (op 0) or ATOMS.CAST.SPIN (op 3), 32-bit: Rb compare, Rc new value.
                // Maxwell ATOMS.CAS takes the new value from Rb+1, so both go to R250/R251.
                let stride = ctx.insn.bits(78, 2);
                let offset = ctx.insn.bits(40, 24);
                let operation = ctx.insn.bits(87, 4);
                if (ctx.insn.words[2] & !0x0180_c0ffu32) != 0
                    || (operation != 0 && operation != 3)
                    || (offset & 3) != 0
                {
                    fail_case!("native shared compare-and-swap mode");
                } else {
                    let predicate = ctx.predicate;
                    let mut address = ctx.insn.bits(24, 8);
                    if stride != 0 && address != 255 {
                        ctx.emit(
                            0x3848_0000_0000_0000
                                | predicate
                                | 252
                                | (u64::from(address) << 8)
                                | (u64::from(stride + 1) << 20),
                        );
                        address = 252;
                    }
                    ctx.emit(
                        0x5c98_0000_0000_0000
                            | predicate
                            | 250
                            | (u64::from(ctx.insn.bits(32, 8)) << 20)
                            | (15u64 << 39),
                    );
                    ctx.emit(
                        0x5c98_0000_0000_0000
                            | predicate
                            | 251
                            | (u64::from(ctx.insn.bits(64, 8)) << 20)
                            | (15u64 << 39),
                    );
                    let spin = operation == 3;
                    ctx.emit(
                        0xee40_0000_0000_0000
                            | predicate
                            | (if spin { 252u64 } else { ctx.dest })
                            | (u64::from(address) << 8)
                            | (250u64 << 20)
                            | (u64::from(offset >> 2) << 30),
                    );
                    if spin && ctx.dest != 255 {
                        ctx.emit(
                            0x5c40_0000_0000_0000
                                | predicate
                                | 252
                                | (252u64 << 8)
                                | (250u64 << 20)
                                | (2u64 << 41)
                                | (7u64 << 48),
                        );
                        ctx.emit(
                            0x3820_0000_0000_0000
                                | predicate
                                | 252
                                | (252u64 << 8)
                                | (1u64 << 20)
                                | (7u64 << 39),
                        );
                        let w = ctx.base(OP_LOP32I) | (252u64 << 8) | (1u64 << 20) | (2u64 << 53);
                        ctx.emit(w);
                    }
                }
            }
            0x3a8 => {
                // ATOMG.E.STRONG.GPU U32 at a 64-bit register address plus an offset.
                let address = ctx.insn.bits(24, 8);
                let operation = ctx.insn.bits(87, 4);
                let offset = ((ctx.insn.bits(40, 24) << 8) as i32) >> 8;
                if (ctx.insn.words[2] & !0x0780_0000u32) != 0x001e_e100
                    || operation > 8
                    || (address & 1) != 0
                    || address >= 246
                    || !(-0x8_0000..=0x7_ffff).contains(&offset)
                {
                    fail_case!("native global atomic register mode");
                } else {
                    let w = ctx.base(0xed00_0000_0000_0000)
                        | (u64::from(address) << 8)
                        | (u64::from(ctx.insn.bits(32, 8)) << 20)
                        | (u64::from((offset as u32) & 0xf_ffff) << 28)
                        | (1u64 << 48)
                        | (u64::from(operation) << 52);
                    ctx.emit(w);
                }
            }
            0x9a8 => {
                // ATOMG.E.ADD.STRONG.GPU U32 through a uniform pointer plus an offset.
                let address = ctx.uniform_register(ctx.insn.bits(64, 6));
                let offset = ((ctx.insn.bits(40, 24) << 8) as i32) >> 8;
                if ctx.insn.bits(24, 8) != 255
                    || !(-0x8_0000..=0x7_ffff).contains(&offset)
                    || (ctx.insn.words[2] & !0x3fu32) != 0x081e_e140
                    || address == u32::MAX
                    || (address & 1) != 0
                {
                    fail_case!("native global atomic mode");
                } else {
                    let w = ctx.base(0xed00_0000_0000_0000)
                        | (u64::from(address) << 8)
                        | (u64::from(ctx.insn.bits(32, 8)) << 20)
                        | (u64::from((offset as u32) & 0xf_ffff) << 28)
                        | (1u64 << 48);
                    ctx.emit(w);
                }
            }
            0x998 | 0x99c => {
                let store = opcode == 0x99c;
                let data = ctx.insn.bits(if store { 32 } else { 16 }, 8);
                let coordinate = ctx.insn.bits(24, 8);
                let handle = ctx.insn.bits(64, 8);
                let channels = ctx.insn.bits(72, 4);
                let dimension = ctx.insn.bits(61, 3);
                let count = channels.count_ones();
                let reserved = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let coord_count = if dimension >= 4 {
                    3u32
                } else if dimension == 3 || dimension == 2 {
                    2u32
                } else {
                    1u32
                };
                if (ctx.insn.words[1] & !if store { 0xe000_00ffu32 } else { 0xe000_0000u32 }) != 0
                    || (ctx.insn.words[2] & !0xfffu32)
                        != (if store { 0x0010_0000 } else { 0x001e_0000 })
                    || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    || (dimension != 1 && dimension != 2 && !(3..=5).contains(&dimension))
                    || channels == 0
                    || handle >= reserved
                    || data + count > reserved
                    || coordinate + coord_count > reserved
                    || (store && ctx.dest != 0)
                    || (!store && !data.is_multiple_of(if count == 3 { 4 } else { count }))
                {
                    fail_case!("native bindless formatted surface mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        (if store { 0xeb20_0000_0000_0000u64 } else { 0xeb00_0000_0000_0000u64 })
                            | predicate
                            | u64::from(data)
                            | (u64::from(coordinate) << 8)
                            | (u64::from(channels) << 20)
                            | (u64::from(dimension) << 33)
                            | (u64::from(handle) << 39),
                    );
                }
            }
            0xb97 => {
                // SULD.P.1D/buffer/2D/2D_ARRAY/3D.IGN, direct descriptor, channel mask at 72-75.
                let binding = ctx.insn.bits(54, 5);
                let offset = ctx.insn.bits(40, 14);
                let coordinate = ctx.insn.bits(24, 8);
                let channels = ctx.insn.bits(72, 4);
                let dimension = ctx.insn.bits(61, 3);
                let reserved = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let count = channels.count_ones();
                let coordinates = if dimension >= 4 {
                    3u32
                } else if dimension == 3 || dimension == 2 {
                    2u32
                } else {
                    1u32
                };
                // Bits 77-80 are the memory order (SM80+): 0 constant, 4 weak, 5/7/10 strong
                // CTA/GPU/system.
                let order = ctx.insn.bits(77, 4);
                let strong = order == 5 || order == 7 || order == 10;
                let known_order = order == 0 || order == 4 || strong;
                let dest_u32 = ctx.dest as u32;
                let max_coord = if dimension >= 4 {
                    252u32
                } else if dimension == 3 || dimension == 2 {
                    253u32
                } else {
                    254u32
                };
                if (ctx.insn.words[2] & !0x1ef00u32) != 0x001e_0000
                    || !known_order
                    || channels == 0
                    || dimension > 5
                    || binding >= 18
                    || offset > 0x1fff
                    || ctx.insn.bits(59, 2) != 0
                    || dest_u32 == 255
                    || coordinate + coordinates > reserved
                    || dest_u32 + count > reserved
                    || !dest_u32.is_multiple_of(if count == 3 { 4 } else { count })
                    || coordinate > max_coord
                {
                    fail_case!("native formatted surface load mode");
                } else if ctx.result.required_texture_buffer != u32::MAX
                    && ctx.result.required_texture_buffer != binding
                {
                    fail_case!("native surface descriptor buffer conflict");
                } else {
                    ctx.result.required_texture_buffer = binding;
                    let predicate = ctx.predicate;
                    if strong {
                        // MEMBAR.GL
                        ctx.emit(0xef98_0000_0000_0000 | predicate | (1u64 << 8));
                    }
                    let w = ctx.base(0xeb00_0000_0000_0000)
                        | (u64::from(coordinate) << 8)
                        | (u64::from(channels) << 20)
                        | (u64::from(dimension) << 33)
                        | (u64::from(offset) << 36)
                        | (1u64 << 51);
                    ctx.emit(w);
                    if strong {
                        ctx.emit(0xef98_0000_0000_0000 | predicate | (1u64 << 8));
                    }
                }
            }
            0xb9d => {
                let binding = ctx.insn.bits(54, 5);
                let offset = ctx.insn.bits(40, 14);
                let data = ctx.insn.bits(32, 8);
                let coordinate = ctx.insn.bits(24, 8);
                let reserved = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                if ctx.insn.words[2] != 0x0010_a900
                    || ctx.insn.bits(61, 3) != 3
                    || ctx.insn.bits(16, 8) != 0
                    || binding >= 18
                    || offset > 0x1fff
                    || ctx.insn.bits(59, 2) != 0
                    || data >= reserved
                    || coordinate + 1 >= reserved
                {
                    fail_case!("native byte-addressed surface store mode");
                } else if !ctx.bind_texture_buffer(binding) {
                    fail_case!("native byte-addressed surface descriptor buffer conflict");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0xeb38_0000_0000_0000
                            | predicate
                            | u64::from(data)
                            | (u64::from(coordinate) << 8)
                            | (4u64 << 20)
                            | (1u64 << 23)
                            | (3u64 << 33)
                            | (u64::from(offset) << 36),
                    );
                }
            }
            0xb9b => {
                // SUST.P.1D/buffer/2D/3D.IGN, direct descriptor.
                let binding = ctx.insn.bits(54, 5);
                let offset = ctx.insn.bits(40, 14);
                let data = ctx.insn.bits(32, 8);
                let coordinate = ctx.insn.bits(24, 8);
                let dimension = ctx.insn.bits(61, 3);
                let mask = ctx.insn.bits(72, 4);
                let mode = ctx.insn.words[2] & !0xf00u32;
                let reserved = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let coordinates = if dimension >= 4 {
                    3u32
                } else if dimension == 3 || dimension == 2 {
                    2u32
                } else {
                    1u32
                };
                let order = ctx.insn.bits(77, 4);
                let strong = mode == 0x0010_a000
                    || ((mode & !0x1e000u32) == 0x0010_0000 && (order == 7 || order == 10));
                let max_coord = if dimension >= 4 {
                    252u32
                } else if dimension == 3 || dimension == 2 {
                    253u32
                } else {
                    254u32
                };
                if mask == 0
                    || (mode != 0x0010_0000 && !strong)
                    || dimension > 5
                    || binding >= 18
                    || offset > 0x1fff
                    || ctx.insn.bits(59, 2) != 0
                    || coordinate + coordinates > reserved
                    || data + mask.count_ones() > reserved
                    || coordinate > max_coord
                {
                    fail_case!("native formatted surface store mode");
                } else {
                    // A second descriptor buffer: SUST.B with the handle loaded into R250.
                    let bindless = !ctx.bind_texture_buffer(binding);
                    let predicate = ctx.predicate;
                    if bindless {
                        ctx.emit(
                            0x4c98_0000_0007_0000
                                | 250
                                | (15u64 << 39)
                                | (u64::from(offset) << 20)
                                | (u64::from(binding) << 34),
                        );
                    }
                    if strong {
                        ctx.emit(0xef98_0000_0000_0000 | predicate | (1u64 << 8));
                    }
                    ctx.emit(
                        0xeb20_0000_0000_0000
                            | predicate
                            | u64::from(data)
                            | (u64::from(coordinate) << 8)
                            | (u64::from(mask) << 20)
                            | (u64::from(dimension) << 33)
                            | (if bindless {
                                250u64 << 39
                            } else {
                                (u64::from(offset) << 36) | (1u64 << 51)
                            }),
                    );
                    if strong {
                        ctx.emit(0xef98_0000_0000_0000 | predicate | (1u64 << 8));
                    }
                }
            }
            0x593 | 0x394 => {
                // SUATOM.D, direct descriptor, or (0x394) a handle in the register at 64-71.
                let register_handle = opcode == 0x394;
                let binding = ctx.insn.bits(54, 5);
                let offset = ctx.insn.bits(40, 14);
                let handle = ctx.insn.bits(64, 8);
                let data = ctx.insn.bits(32, 8);
                let coordinate = ctx.insn.bits(24, 8);
                let dimension = ctx.insn.bits(61, 3);
                let operation = ctx.insn.bits(87, 4);
                let coordinates = if dimension >= 4 {
                    3u32
                } else if dimension == 3 || dimension == 2 {
                    2u32
                } else {
                    1u32
                };
                let reserved = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                if (ctx.insn.words[2] & !(0x0780_0000u32 | if register_handle { 0xff } else { 0 }))
                    != 0x001e_e000
                    || operation > 8
                    || dimension > 5
                    || (if register_handle {
                        ctx.insn.bits(40, 21) != 0 || handle >= reserved
                    } else {
                        binding >= 18 || offset > 0x1fff || ctx.insn.bits(59, 2) != 0
                    })
                    || coordinate + coordinates > reserved
                    || (data != 255 && data >= reserved)
                    || (ctx.dest != 255 && ctx.dest >= u64::from(reserved))
                    || (ctx.insn.words[3] & 0xc000_01ff) != 0
                {
                    fail_case!("native formatted surface atomic mode");
                } else if !register_handle
                    && ctx.result.required_texture_buffer != u32::MAX
                    && ctx.result.required_texture_buffer != binding
                {
                    fail_case!("native surface descriptor buffer conflict");
                } else {
                    if !register_handle {
                        ctx.result.required_texture_buffer = binding;
                    }
                    // Maxwell SUATOM: bindless 54 with handle register at 39, else bound offset 36.
                    let w = ctx.base(0xea00_0000_0000_0000)
                        | (u64::from(coordinate) << 8)
                        | (u64::from(data) << 20)
                        | (u64::from(operation) << 29)
                        | (u64::from(dimension) << 33)
                        | (if register_handle {
                            (1u64 << 54) | (u64::from(handle) << 39)
                        } else {
                            u64::from(offset) << 36
                        });
                    ctx.emit(w);
                }
            }
            0x59f | 0x3a0 => {
                // SURED.D.STRONG.{GPU,SYS}.IGN U32, direct descriptor or register handle (0x3a0).
                let register_handle = opcode == 0x3a0;
                let binding = ctx.insn.bits(54, 5);
                let offset = ctx.insn.bits(40, 14);
                let handle = ctx.insn.bits(64, 8);
                let data = ctx.insn.bits(32, 8);
                let coordinate = ctx.insn.bits(24, 8);
                let dimension = ctx.insn.bits(61, 3);
                let coordinates = if dimension == 1 {
                    1u32
                } else if dimension >= 4 {
                    3u32
                } else {
                    2u32
                };
                let reserved = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let mode =
                    ctx.insn.words[2] & !(0x0380_0000u32 | if register_handle { 0xff } else { 0 });
                if (mode != 0x0010_e000 && mode != 0x0011_4000)
                    || (dimension != 1
                        && dimension != 3
                        && dimension != 5
                        && (dimension != 4 || register_handle))
                    || (if register_handle {
                        ctx.insn.bits(40, 21) != 0 || handle >= reserved
                    } else {
                        binding >= 18 || offset > 0x1fff || ctx.insn.bits(59, 2) != 0
                    })
                    || coordinate + coordinates > reserved
                {
                    fail_case!("native surface reduction mode");
                } else if !register_handle
                    && ctx.result.required_texture_buffer != u32::MAX
                    && ctx.result.required_texture_buffer != binding
                {
                    fail_case!("native surface descriptor buffer conflict");
                } else {
                    if !register_handle {
                        ctx.result.required_texture_buffer = binding;
                    }
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0xeb40_0000_0000_0000
                            | predicate
                            | u64::from(data)
                            | (u64::from(coordinate) << 8)
                            | (u64::from(ctx.insn.bits(87, 3)) << 24)
                            | (u64::from(dimension) << 33)
                            | (if register_handle {
                                u64::from(handle) << 39
                            } else {
                                (u64::from(offset) << 36) | (1u64 << 51)
                            }),
                    );
                }
            }
            0x301 => {
                // BREV register.
                if ctx.insn.words[2] != 0 || ctx.insn.words[1] > 255 {
                    fail_case!("native bit reverse mode");
                } else {
                    let w = ctx.base(0x3828_0000_0000_0000)
                        | (u64::from(ctx.insn.words[1]) << 8)
                        | (1u64 << 39)
                        | (1u64 << 40);
                    ctx.emit(w);
                }
            }
            0x219 | 0xa19 | 0xc19 => {
                // U32 register (or cbuf, 0xa19, or uniform, 0xc19) shifts with a zero word outside
                // the selected result.
                let low = ctx.insn.bits(24, 8);
                let high = ctx.insn.bits(64, 8);
                let constant = opcode == 0xa19;
                let shift = if opcode == 0xc19 {
                    ctx.uniform_register(ctx.insn.bits(32, 8))
                } else if constant {
                    251u32
                } else {
                    ctx.insn.bits(32, 8)
                };
                let shift_operand = if constant {
                    ctx.valid_cbuf() && ctx.insn.bits(62, 2) == 0
                } else {
                    ctx.insn.words[1] <= 255
                };
                let right = ctx.insn.bits(76, 1) != 0;
                let high_result = ctx.insn.bits(80, 1) != 0;
                let fast_mask = if opcode == 0xc19 { !0x0800_0000u32 } else { !0u32 };
                if (opcode == 0x219 || opcode == 0xc19)
                    && shift_operand
                    && shift != u32::MAX
                    && (ctx.insn.words[2] & fast_mask & !0xffu32) == 0x0000_1200
                {
                    let dest_u32 = ctx.dest as u32;
                    ctx.right_shift_u64_low(dest_u32, low, high, shift);
                } else if opcode == 0x219
                    && low == 255
                    && shift_operand
                    && (ctx.insn.words[2] & !0x8ffu32) == 0x0001_1400
                    && (ctx.insn.words[3] & 0xc000_01ff) == 0
                {
                    let wrap = ctx.insn.bits(75, 1) != 0;
                    if !wrap {
                        let predicate = ctx.predicate;
                        ctx.emit(
                            0x3820_0000_0000_0000
                                | predicate
                                | 250
                                | (u64::from(shift) << 8)
                                | (31u64 << 20)
                                | (7u64 << 39),
                        );
                    }
                    let w = ctx.base(0x5c28_0000_0000_0000)
                        | (u64::from(high) << 8)
                        | (u64::from(if wrap { shift } else { 250 }) << 20)
                        | (1u64 << 39)
                        | (1u64 << 48);
                    ctx.emit(w);
                } else if right
                    && !high_result
                    && high == 255
                    && ctx.insn.bits(73, 2) == 3
                    && shift != u32::MAX
                    && shift_operand
                    && (ctx.insn.words[2]
                        & !(0x0001_18ffu32 | if opcode == 0xc19 { 0x0800_0000 } else { 0 }))
                        == 0x0000_0600
                {
                    // SHF.R.U32 of the low word with a zero high word: a plain logical right shift.
                    if constant {
                        ctx.materialize(2, 0, 251, false, false);
                    }
                    let w = ctx.base(0x5c28_0000_0000_0000)
                        | (u64::from(low) << 8)
                        | (u64::from(shift) << 20);
                    ctx.emit(w);
                } else if !shift_operand
                    || ctx.insn.bits(73, 2) != 3
                    || shift == u32::MAX
                    || (ctx.insn.words[2]
                        & !(0x0001_18ffu32 | if opcode == 0xc19 { 0x0800_0000 } else { 0 }))
                        != 0x0000_0600
                    || (if right {
                        !high_result || low != 255
                    } else if high_result {
                        low != 255
                    } else {
                        high != 255
                    })
                {
                    fail_case!("native register shift mode");
                } else {
                    if constant {
                        ctx.materialize(2, 0, 251, false, false);
                    }
                    let w =
                        ctx.base(if right { 0x5cf8_0000_0000_0000 } else { 0x5bf8_0000_0000_0000 })
                            | (u64::from(if right { high } else { 255 }) << 8)
                            | (u64::from(shift) << 20)
                            | (u64::from(if right {
                                255
                            } else if high_result {
                                high
                            } else {
                                low
                            }) << 39)
                            | (u64::from(ctx.insn.bits(75, 1)) << 50);
                    ctx.emit(w);
                }
            }
            0x300 | 0xd00 => {
                // FLO, including a uniform source.
                if (ctx.insn.words[2] & !(0x600u32 | if opcode == 0xd00 { 0x0800_0000 } else { 0 }))
                    != 0x000e_0000
                {
                    fail_case!("native leading bit mode");
                } else {
                    let source = ctx.operand(1, false);
                    let w = ctx.base(0x5c30_0000_0000_0000)
                        | (u64::from(source) << 20)
                        | (u64::from(ctx.insn.bits(63, 1)) << 40)
                        | (u64::from(ctx.insn.bits(74, 1)) << 41)
                        | (u64::from(ctx.insn.bits(73, 1)) << 48);
                    ctx.emit(w);
                }
            }
            0x309 | 0xd09 => {
                // POPC, including a uniform source.
                if ctx.insn.words[2] != if opcode == 0xd09 { 0x0800_0000 } else { 0 } {
                    fail_case!("native population count mode");
                } else {
                    let source = ctx.operand(1, false);
                    let w = ctx.base(0x5c08_0000_0000_0000)
                        | (u64::from(source) << 20)
                        | (u64::from(ctx.insn.bits(63, 1)) << 40);
                    ctx.emit(w);
                }
            }
            0x918 => {
                if ctx.insn.words[1] != 0 || ctx.insn.words[2] != 0 {
                    fail_case!("native NOP mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(0x50b0_0000_0000_0f00 | predicate);
                }
            }
            0x992 => {
                // MEMBAR.SC: preserve workgroup/device visibility.
                let scope = ctx.insn.bits(76, 3);
                if ctx.insn.words[1] != 0
                    || ctx.insn.words[2] != (scope << 12)
                    || (scope != 0 && scope != 2 && scope != 3 && scope != 5)
                {
                    fail_case!("native memory barrier scope");
                } else {
                    let legacy_scope = if scope == 0 {
                        0u32
                    } else if scope == 2 {
                        1
                    } else if scope == 3 {
                        2
                    } else {
                        3
                    };
                    let predicate = ctx.predicate;
                    ctx.emit(0xef98_0000_0000_0000 | predicate | (u64::from(legacy_scope) << 8));
                }
            }
            0x9ab => {
                // ERRBAR: wait for prior memory operations on the host backend.
                if ctx.insn.words[1] != 0 || ctx.insn.words[2] != 0 {
                    fail_case!("native error barrier mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(0xef98_0000_0000_0000 | predicate | (1u64 << 8));
                }
            }
            0xb1d => {
                // BAR.SYNC 0 (bit 80: .DEFER_BLOCKING), full workgroup.
                if ctx.insn.words[1] != 0
                    || (ctx.insn.words[2] & !0x10000u32) != 0
                    || native_predicate != 7
                {
                    fail_case!("native workgroup barrier mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0xf0a8_0000_0000_0000
                            | predicate
                            | (1u64 << 43)
                            | (1u64 << 44)
                            | (1u64 << 39)
                            | (7u64 << 39),
                    );
                }
            }
            0xfae => {
                // LDGSTS.E.BYPASS.128 [shared], [global.64], enable.
                // Complete copies synchronously. Disabled sources zero-fill without touching global memory.
                let shared = ctx.dest as u32;
                let global = ctx.insn.bits(24, 8);
                let limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let promoted_copy = (ctx.insn.words[2] & !0x0780_003fu32) == 0x0810_1d40;
                let descriptor = ctx.insn.bits(64, 6);
                let descriptor_copy = (ctx.insn.words[2] & !0x0380_007fu32) == 0x0c10_1c00
                    && descriptor < 63
                    && (descriptor & 1) == 0;
                if (ctx.insn.words[1] & 0x0000_f000) != 0
                    || (!promoted_copy && !descriptor_copy)
                    || shared >= limit
                    || (global & 1) != 0
                    || global + 1 >= limit
                {
                    fail_case!("native global-to-shared copy mode");
                } else {
                    let global_offset = ((ctx.insn.bits(32, 12) << 20) as i32) >> 20;
                    let shared_offset = ((ctx.insn.bits(48, 16) << 16) as i32) >> 12;
                    for component in 0..4u32 {
                        ctx.mov_imm(248 + component, 0);
                    }
                    let enable = ctx.insn.bits(87, 3)
                        | (ctx.insn.bits(if promoted_copy { 90 } else { 70 }, 1) << 3);
                    let skip = ctx.result.instructions.len() as u32;
                    ctx.emit(0);
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0xeed0_0000_0000_0000
                            | predicate
                            | 248
                            | (u64::from(global) << 8)
                            | (u64::from((global_offset as u32) & 0xff_ffff) << 20)
                            | (1u64 << 45)
                            | (6u64 << 48),
                    );
                    let target = ctx.result.instructions.len() as u32;
                    let distance = address_of(target) - address_of(skip) - 8;
                    ctx.result.instructions[skip as usize] = 0xe240_0000_0000_000f
                        | (u64::from(enable ^ 8u32) << 16)
                        | (u64::from(distance) << 20);
                    ctx.emit(
                        0xef58_0000_0000_0000
                            | predicate
                            | 248
                            | (u64::from(shared) << 8)
                            | (u64::from((shared_offset as u32) & 0xff_ffff) << 20)
                            | (6u64 << 48),
                    );
                }
            }
            0x388 | 0x984 | 0x988 => {
                // Shared memory load/store with scaled register offsets.
                let width = ctx.insn.bits(73, 3);
                let stride = ctx.insn.bits(78, 2);
                // LDS [Ra.Xn + URb + offset]: bit 91 adds a uniform register (bits 32-39).
                // STS with a uniform base (0x988) has it in bits 64-71, data at 32.
                let uniform_base =
                    (opcode == 0x984 || opcode == 0x988) && ctx.insn.bits(91, 1) != 0;
                let base_register = if uniform_base {
                    ctx.uniform_register(ctx.insn.bits(if opcode == 0x988 { 64 } else { 32 }, 8))
                } else {
                    255u32
                };
                let ignored = if uniform_base {
                    if opcode == 0x988 { 0x0800_00ffu32 } else { 0x0800_0000u32 }
                } else {
                    0u32
                };
                if width > 6
                    || (ctx.insn.words[2] & !ignored) != ((width << 9) | (stride << 14))
                    || (opcode == 0x984 && !uniform_base && ctx.insn.bits(32, 8) != 0)
                    || (opcode == 0x988 && !uniform_base)
                    || base_register == u32::MAX
                {
                    fail_case!("native shared memory addressing mode");
                } else {
                    let store = opcode != 0x984;
                    let mut data = if store { ctx.insn.bits(32, 8) } else { ctx.dest as u32 };
                    // Maxwell STS takes wider data only from an even register, which RZ is not:
                    // store zeros wider than one register from zeroed scratch registers and build
                    // the address in R246 instead of R250.
                    let mut address_temp = 250u32;
                    if store && data == 255 && width > 4 {
                        data = 248;
                        for i in 0..(1u32 << (width - 4)) {
                            ctx.mov_imm(data + i, 0);
                        }
                        address_temp = 246;
                    }
                    let mut address = ctx.insn.bits(24, 8);
                    let predicate = ctx.predicate;
                    if stride != 0 && address != 255 {
                        ctx.emit(
                            0x3848_0000_0000_0000
                                | predicate
                                | u64::from(address_temp)
                                | (u64::from(address) << 8)
                                | (u64::from(stride + 1) << 20),
                        );
                        address = address_temp;
                    }
                    if base_register != 255 {
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | u64::from(address_temp)
                                | (u64::from(address) << 8)
                                | (u64::from(base_register) << 20),
                        );
                        address = address_temp;
                    }
                    ctx.emit(
                        (if store { 0xef58_0000_0000_0000u64 } else { 0xef48_0000_0000_0000u64 })
                            | predicate
                            | u64::from(data)
                            | (u64::from(address) << 8)
                            | (u64::from(ctx.insn.bits(40, 24)) << 20)
                            | (u64::from(width) << 48),
                    );
                }
            }
            0x23a => {
                // MOVM.16.MT88: transpose an 8x8 16-bit matrix held one row pair per lane.
                // Lane t holds row t/4, columns 2(t%4)..+1; each half comes from lane
                // 8(t%4) + t/8 (+4) at half (t/4)%2.
                let source = ctx.insn.bits(24, 8);
                if ctx.insn.words[1] != 0
                    || ctx.insn.words[2] != 0
                    || source >= 246
                    || ctx.dest >= 246
                {
                    fail_case!("native matrix move mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(0xf0c8_0000_0000_0000 | predicate | 246); // laneid
                    ctx.emit(OP_LOP32I | predicate | 249 | (246u64 << 8) | (3u64 << 20));
                    ctx.emit(
                        0x3848_0000_0000_0000 | predicate | 249 | (249u64 << 8) | (3u64 << 20),
                    ); // 8(t%4)
                    ctx.emit(
                        0x3828_0000_0000_0000 | predicate | 247 | (246u64 << 8) | (3u64 << 20),
                    ); // t/8
                    ctx.emit(
                        0x5c10_0000_0000_0000 | predicate | 249 | (249u64 << 8) | (247u64 << 20),
                    );
                    ctx.emit(
                        0xef10_0000_0000_0000
                            | predicate
                            | 247
                            | (u64::from(source) << 8)
                            | (249u64 << 20)
                            | (1u64 << 29)
                            | (31u64 << 34)
                            | (7u64 << 48),
                    );
                    ctx.emit(
                        0x1c00_0000_0000_0000 | predicate | 249 | (249u64 << 8) | (4u64 << 20),
                    );
                    ctx.emit(
                        0xef10_0000_0000_0000
                            | predicate
                            | 248
                            | (u64::from(source) << 8)
                            | (249u64 << 20)
                            | (1u64 << 29)
                            | (31u64 << 34)
                            | (7u64 << 48),
                    );
                    ctx.emit(
                        0x3828_0000_0000_0000 | predicate | 249 | (246u64 << 8) | (2u64 << 20),
                    );
                    ctx.emit(OP_LOP32I | predicate | 249 | (249u64 << 8) | (1u64 << 20));
                    ctx.emit(
                        0x3848_0000_0000_0000 | predicate | 249 | (249u64 << 8) | (4u64 << 20),
                    ); // 0 or 16
                    ctx.emit(
                        0x5c28_0000_0000_0000 | predicate | 247 | (247u64 << 8) | (249u64 << 20),
                    );
                    ctx.emit(OP_LOP32I | predicate | 247 | (247u64 << 8) | (0xffffu64 << 20));
                    ctx.emit(
                        0x5c28_0000_0000_0000 | predicate | 248 | (248u64 << 8) | (249u64 << 20),
                    );
                    let w = ctx.base(0x5c18_0000_0000_0000)
                        | (248u64 << 8)
                        | (247u64 << 20)
                        | (16u64 << 39);
                    ctx.emit(w);
                }
            }
            0x23c => {
                // HMMA.1688/.16816.F16, software warp expansion (no tensor extension required).
                let a = ctx.insn.bits(24, 8);
                let b = ctx.insn.bits(32, 8);
                let c = ctx.insn.bits(64, 8);
                let mode = ctx.insn.words[2] & !0xffu32;
                let depth = if mode == 0 { 8u32 } else { 16u32 };
                let a_count = depth / 4;
                let b_count = depth / 8;
                let limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let dest_u32 = ctx.dest as u32;
                if native_predicate != 7
                    || (mode != 0 && mode != 0x800)
                    || (ctx.insn.words[1] & !0xffu32) != 0
                    || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    || !dest_u32.is_multiple_of(2)
                    || dest_u32 + 2 > limit
                    || !a.is_multiple_of(a_count)
                    || a + a_count > limit
                    || !b.is_multiple_of(b_count)
                    || b + b_count > limit
                    || (c != 255 && (!c.is_multiple_of(2) || c + 2 > limit))
                {
                    fail_case!("native half matrix multiply mode");
                } else if compact_matrix {
                    // Software collective: bit 48 tags software; bit 49 selects K=8 rather than K=16.
                    let w = ctx.base(0x5d30_0000_0000_0000)
                        | (u64::from(a) << 8)
                        | (u64::from(b) << 20)
                        | (u64::from(c) << 39)
                        | (1u64 << 48)
                        | (u64::from(depth == 8) << 49);
                    ctx.emit(w);
                } else {
                    // Four accumulators and five temporaries, all in R246..R254.
                    let predicate = ctx.predicate;
                    for row in 0..2u32 {
                        for col in 0..2u32 {
                            let c_reg = if c == 255 { 255 } else { c + row };
                            ctx.extract_half(
                                HalfSource {
                                    reg: c_reg,
                                    swizzle: 0,
                                    absolute: false,
                                    negate: false,
                                },
                                col,
                                246 + row * 2 + col,
                            );
                        }
                    }
                    for pair in 0..(depth / 2) {
                        ctx.emit(0xf0c8_0000_0000_0000 | predicate | 250); // LaneId
                        ctx.emit(OP_LOP32I | predicate | 251 | (250u64 << 8) | (3u64 << 20));
                        ctx.emit(
                            0x3848_0000_0000_0000 | predicate | 251 | (251u64 << 8) | (3u64 << 20),
                        );
                        ctx.emit(OP_LOP32I | predicate | 250 | (250u64 << 8) | (0x1cu64 << 20));
                        ctx.mov_imm(254, pair & 3);
                        for reg in [250u32, 251u32] {
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | u64::from(reg)
                                    | (u64::from(reg) << 8)
                                    | (254u64 << 20),
                            );
                        }
                        for row in 0..2u32 {
                            for half in 0..2u32 {
                                let a_src = a + (if pair >= 4 { 2 } else { 0 }) + row;
                                ctx.emit(
                                    0xef10_0000_0000_0000
                                        | predicate
                                        | 252
                                        | (u64::from(a_src) << 8)
                                        | (250u64 << 20)
                                        | (1u64 << 29)
                                        | (0x1fu64 << 34)
                                        | (7u64 << 48),
                                );
                                ctx.extract_half(
                                    HalfSource {
                                        reg: 252,
                                        swizzle: 0,
                                        absolute: false,
                                        negate: false,
                                    },
                                    half,
                                    252,
                                );
                                for col in 0..2u32 {
                                    ctx.mov_imm(254, col * 4);
                                    ctx.emit(
                                        0x5c10_0000_0000_0000
                                            | predicate
                                            | 254
                                            | (251u64 << 8)
                                            | (254u64 << 20),
                                    );
                                    ctx.emit(
                                        0xef10_0000_0000_0000
                                            | predicate
                                            | 253
                                            | (u64::from(b + pair / 4) << 8)
                                            | (254u64 << 20)
                                            | (1u64 << 29)
                                            | (0x1fu64 << 34)
                                            | (7u64 << 48),
                                    );
                                    ctx.extract_half(
                                        HalfSource {
                                            reg: 253,
                                            swizzle: 0,
                                            absolute: false,
                                            negate: false,
                                        },
                                        half,
                                        253,
                                    );
                                    let acc = 246 + row * 2 + col;
                                    ctx.emit(
                                        0x5980_0000_0000_0000
                                            | predicate
                                            | u64::from(acc)
                                            | (252u64 << 8)
                                            | (253u64 << 20)
                                            | (u64::from(acc) << 39),
                                    );
                                }
                            }
                        }
                        if (pair & 3) == 3 {
                            for reg in 246..250u32 {
                                ctx.emit(
                                    0x5ca8_0000_0000_0000
                                        | predicate
                                        | u64::from(reg)
                                        | (1u64 << 8)
                                        | (2u64 << 10)
                                        | (u64::from(reg) << 20),
                                );
                                if pair + 1 < depth / 2 {
                                    ctx.extract_half(
                                        HalfSource {
                                            reg,
                                            swizzle: 2,
                                            absolute: false,
                                            negate: false,
                                        },
                                        0,
                                        reg,
                                    );
                                }
                            }
                        }
                    }
                    for row in 0..2u32 {
                        ctx.emit(
                            0x5c18_0000_0000_0000
                                | predicate
                                | u64::from(dest_u32 + row)
                                | (u64::from(247 + row * 2) << 8)
                                | (u64::from(246 + row * 2) << 20)
                                | (16u64 << 39),
                        );
                    }
                }
            }
            0x83b => {
                // LDSM.16.M88.{1,2,4} (ldmatrix): 8x8 16-bit matrices from shared memory.
                // Emulated with SHFL.IDX + LDS.32 (or LDS.U16 for .MT88).
                let count = 1u32 << ctx.insn.bits(72, 2);
                let transpose = ctx.insn.bits(78, 1) != 0;
                let uniform_offset = ctx.insn.bits(91, 1) != 0;
                let limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let dest_u32 = ctx.dest as u32;
                if native_predicate != 7
                    || ctx.insn.bits(72, 2) == 3
                    || (ctx.insn.words[2] & !0x0800_4300u32) != 0
                    || (!uniform_offset && ctx.insn.bits(32, 8) != 0)
                    || !dest_u32.is_multiple_of(count)
                    || dest_u32 + count > limit
                {
                    fail_case!("native matrix load mode");
                } else {
                    let mut address = ctx.insn.bits(24, 8);
                    let offset = u64::from(ctx.insn.bits(40, 24));
                    let predicate = ctx.predicate;
                    let mut ok = true;
                    if uniform_offset {
                        let uniform = ctx.uniform_register(ctx.insn.bits(32, 8));
                        if uniform == u32::MAX {
                            fail_case!("native matrix load uniform offset");
                            ok = false;
                        } else {
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 254
                                    | (u64::from(address) << 8)
                                    | (u64::from(uniform) << 20),
                            );
                            address = 254;
                        }
                    } else if address != 255 && address >= dest_u32 && address < dest_u32 + count {
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 254
                                | (u64::from(address) << 8)
                                | (255u64 << 20),
                        );
                        address = 254;
                    }
                    if ok {
                        if transpose {
                            // .MT88: lane t receives stored rows 2(t%4) and 2(t%4)+1 at col t/4.
                            ctx.emit(0xf0c8_0000_0000_0000 | predicate | 246); // laneid
                            ctx.emit(OP_LOP32I | predicate | 247 | (246u64 << 8) | (3u64 << 20));
                            ctx.emit(
                                0x3848_0000_0000_0000
                                    | predicate
                                    | 247
                                    | (247u64 << 8)
                                    | (1u64 << 20),
                            ); // row 2(t%4)
                            ctx.emit(
                                0x3828_0000_0000_0000
                                    | predicate
                                    | 248
                                    | (246u64 << 8)
                                    | (2u64 << 20),
                            );
                            ctx.emit(
                                0x3848_0000_0000_0000
                                    | predicate
                                    | 248
                                    | (248u64 << 8)
                                    | (1u64 << 20),
                            ); // byte 2(t/4)
                            for matrix in 0..count {
                                for half in 0..2u32 {
                                    ctx.emit(
                                        0x1c00_0000_0000_0000
                                            | predicate
                                            | 249
                                            | (247u64 << 8)
                                            | (u64::from(matrix * 8 + half) << 20),
                                    );
                                    ctx.emit(
                                        0xef10_0000_0000_0000
                                            | predicate
                                            | 250
                                            | (u64::from(address) << 8)
                                            | (249u64 << 20)
                                            | (1u64 << 29)
                                            | (31u64 << 34)
                                            | (7u64 << 48),
                                    );
                                    ctx.emit(
                                        0x5c10_0000_0000_0000
                                            | predicate
                                            | 250
                                            | (250u64 << 8)
                                            | (248u64 << 20),
                                    );
                                    ctx.emit(
                                        0xef48_0000_0000_0000
                                            | predicate
                                            | u64::from(251 + half)
                                            | (250u64 << 8)
                                            | (offset << 20)
                                            | (2u64 << 48),
                                    ); // LDS.U16
                                }
                                ctx.emit(
                                    0x5c18_0000_0000_0000
                                        | predicate
                                        | u64::from(dest_u32 + matrix)
                                        | (252u64 << 8)
                                        | (251u64 << 20)
                                        | (16u64 << 39),
                                );
                            }
                        } else {
                            ctx.emit(0xf0c8_0000_0000_0000 | predicate | 250); // S2R laneid
                            ctx.emit(
                                0x3828_0000_0000_0000
                                    | predicate
                                    | 251
                                    | (250u64 << 8)
                                    | (2u64 << 20),
                            ); // row
                            ctx.emit(OP_LOP32I | predicate | 250 | (250u64 << 8) | (3u64 << 20));
                            ctx.emit(
                                0x3848_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (250u64 << 8)
                                    | (2u64 << 20),
                            ); // column bytes
                            for matrix in 0..count {
                                let mut lane = 251u32;
                                if matrix != 0 {
                                    ctx.emit(
                                        0x1c00_0000_0000_0000
                                            | predicate
                                            | 252
                                            | (251u64 << 8)
                                            | (u64::from(matrix * 8) << 20),
                                    );
                                    lane = 252;
                                }
                                ctx.emit(
                                    0xef10_0000_0000_0000
                                        | predicate
                                        | 253
                                        | (u64::from(address) << 8)
                                        | (u64::from(lane) << 20)
                                        | (1u64 << 29)
                                        | (31u64 << 34)
                                        | (7u64 << 48),
                                );
                                ctx.emit(
                                    0x5c10_0000_0000_0000
                                        | predicate
                                        | 253
                                        | (253u64 << 8)
                                        | (250u64 << 20),
                                );
                                ctx.emit(
                                    0xef48_0000_0000_0000
                                        | predicate
                                        | u64::from(dest_u32 + matrix)
                                        | (253u64 << 8)
                                        | (offset << 20)
                                        | (4u64 << 48),
                                );
                            }
                        }
                    }
                }
            }
            0x919 | 0x9c3 => {
                // S2R / S2UR: special registers handled by Maxwell S2R.
                let special = ctx.insn.bits(72, 8);
                if special == 132 && ctx.insn.words[1] == 0 && ctx.insn.words[2] == (special << 8) {
                    // SR_VARIABLE_RATE: without variable-rate shading every fragment is 1x1,
                    // width and height in bytes 1 and 2.
                    let target = if opcode == 0x9c3 {
                        ctx.uniform_register(ctx.dest as u32)
                    } else {
                        ctx.dest as u32
                    };
                    if target == u32::MAX {
                        fail_case!("native uniform special destination");
                    } else {
                        ctx.mov_imm(target, 0x0001_0100);
                    }
                } else if ctx.insn.words[1] != 0
                    || ctx.insn.words[2] != (special << 8)
                    || (special != 0
                        && !(17..=19).contains(&special)
                        && !(29..=35).contains(&special)
                        && special != 37
                        && special != 38
                        && special != 39
                        && !(56..=60).contains(&special))
                {
                    fail_case!("native special register");
                } else {
                    let target = if opcode == 0x9c3 {
                        ctx.uniform_register(ctx.dest as u32)
                    } else {
                        ctx.dest as u32
                    };
                    if target == u32::MAX {
                        fail_case!("native uniform special destination");
                    } else {
                        let predicate = ctx.predicate;
                        ctx.emit(
                            0xf0c8_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (u64::from(special) << 20),
                        );
                    }
                }
            }
            0x28c | 0x88c => {
                let output = ctx.insn.bits(81, 3);
                let a = ctx.uniform_register(ctx.insn.bits(24, 8));
                let b = if opcode == 0x88c {
                    252u32
                } else {
                    ctx.uniform_register(ctx.insn.bits(32, 8))
                };
                let combine = ctx.insn.bits(87, 3);
                let combine_op = ctx.insn.bits(74, 2);
                if output > 6
                    || ctx.insn.bits(84, 3) != 7
                    || combine_op == 3
                    || a == u32::MAX
                    || b == u32::MAX
                {
                    fail_case!("native uniform comparison mode");
                } else if ctx.insn.bits(72, 1) != 0 {
                    // Uniform ISETP.EX (bit 72): the high-word half of a 64-bit uniform compare.
                    // The low words' result comes in as UPn at bits 68-70 (negated by 71). As for
                    // the register form, EQ is high equal AND low, NE high different OR low, and
                    // the orderings high strictly ordered OR (high equal AND low).
                    let compare = ctx.insn.bits(76, 3);
                    let low = ctx.insn.bits(68, 4);
                    let low_slot = if (low & 7) == 7 { 7u32 } else { 6 - (low & 7) };
                    let combine_slot = if combine == 7 { 7u32 } else { 6 - combine };
                    let output_slot = 6 - output;
                    let guarded = native_predicate != 7;
                    let ordering = compare != 2 && compare != 5;
                    let free_slot = |skip: u32| -> u32 {
                        for slot in 0..7u32 {
                            if slot == skip
                                || slot == output_slot
                                || slot == low_slot
                                || slot == combine_slot
                                || (guarded && slot == guard_slot)
                            {
                                continue;
                            }
                            return slot;
                        }
                        7
                    };
                    let scratch_a = free_slot(7);
                    let scratch_b = if ordering { free_slot(scratch_a) } else { scratch_a };
                    if compare == 0 || compare == 7 || scratch_a == 7 || scratch_b == 7 {
                        fail_case!("native extended integer comparison mode");
                    } else {
                        let low_mask = if (low & 7) == 7 { 0u32 } else { 1u32 << low_slot };
                        let combine_mask = if combine == 7 { 0u32 } else { 1u32 << combine_slot };
                        let output_mask = 1u32 << output_slot;
                        let scratch_mask =
                            (1u32 << scratch_a) | if ordering { 1u32 << scratch_b } else { 0 };
                        let load_mask = low_mask
                            | combine_mask
                            | if guarded { output_mask | (1u32 << guard_slot) } else { 0 };
                        let ex_mask = load_mask | scratch_mask | output_mask;
                        let ex_guard = u64::from(if guarded {
                            (native_predicate & 8) | guard_slot
                        } else {
                            7u32
                        }) << 16;
                        if opcode == 0x88c {
                            ctx.emit(
                                OP_MOV32I
                                    | (7u64 << 16)
                                    | 252
                                    | (15u64 << 12)
                                    | (u64::from(ctx.insn.words[1]) << 20),
                            );
                        }
                        ctx.emit(
                            0x38e8_0000_0007_0000
                                | 253
                                | (255u64 << 8)
                                | (u64::from(ex_mask) << 20),
                        );
                        if load_mask != 0 {
                            ctx.emit(
                                0x38f0_0000_0007_0000
                                    | (239u64 << 8)
                                    | (u64::from(load_mask) << 20),
                            );
                        }
                        let signed_bit = u64::from(ctx.insn.bits(73, 1)) << 48;
                        let isetp = |operation: u32,
                                     input: u32,
                                     boolean_op: u32,
                                     destination: u32|
                         -> u64 {
                            0x5b60_0000_0000_0000
                                | ex_guard
                                | 7
                                | (u64::from(destination) << 3)
                                | (u64::from(a) << 8)
                                | (u64::from(b) << 20)
                                | (u64::from(input & 7) << 39)
                                | (u64::from(input >> 3) << 42)
                                | (u64::from(boolean_op) << 45)
                                | signed_bit
                                | (u64::from(operation) << 49)
                        };
                        const AND: u32 = 0;
                        const OR: u32 = 1;
                        const LT: u32 = 1;
                        const EQ: u32 = 2;
                        const GT: u32 = 4;
                        const NE: u32 = 5;
                        let low_input = low_slot | ((low >> 3) << 3);
                        if compare == EQ {
                            ctx.emit(isetp(EQ, low_input, AND, scratch_a));
                        } else if compare == NE {
                            ctx.emit(isetp(NE, low_input, OR, scratch_a));
                        } else {
                            ctx.emit(isetp(EQ, low_input, AND, scratch_a));
                            ctx.emit(isetp(
                                if compare <= 3 { LT } else { GT },
                                scratch_a,
                                OR,
                                scratch_b,
                            ));
                        }
                        let compare_slot = if ordering { scratch_b } else { scratch_a };
                        ctx.emit(
                            0x5090_0000_0000_0000
                                | ex_guard
                                | 7
                                | (u64::from(output_slot) << 3)
                                | (u64::from(compare_slot) << 12)
                                | (7u64 << 29)
                                | (u64::from(combine_slot) << 39)
                                | (u64::from(ctx.insn.bits(90, 1)) << 42)
                                | (u64::from(combine_op) << 45),
                        );
                        ctx.emit(
                            0x38e8_0000_0007_0000
                                | 239
                                | (239u64 << 8)
                                | (u64::from(output_mask) << 20),
                        );
                        ctx.emit(
                            0x38f0_0000_0007_0000 | (253u64 << 8) | (u64::from(ex_mask) << 20),
                        );
                    }
                } else {
                    let temporary = 6 - output;
                    let combine_slot = if combine == 7 { 7u32 } else { 6 - combine };
                    let combine_mask = if combine == 7 { 0u32 } else { 1u32 << combine_slot };
                    let guarded = native_predicate != 7;
                    let temporary_mask = 1u32 << temporary;
                    let load_mask = combine_mask
                        | if guarded { temporary_mask | (1u32 << guard_slot) } else { 0 };
                    let mask = temporary_mask | load_mask;
                    if opcode == 0x88c {
                        ctx.emit(
                            OP_MOV32I
                                | (7u64 << 16)
                                | 252
                                | (15u64 << 12)
                                | (u64::from(ctx.insn.words[1]) << 20),
                        );
                    }
                    ctx.emit(0x38e8_0000_0007_0000 | 253 | (255u64 << 8) | (u64::from(mask) << 20));
                    if load_mask != 0 {
                        ctx.emit(
                            0x38f0_0000_0007_0000 | (239u64 << 8) | (u64::from(load_mask) << 20),
                        );
                    }
                    let pred_field =
                        if guarded { (native_predicate & 8) | guard_slot } else { 7u32 };
                    ctx.emit(
                        0x5b60_0000_0000_0000
                            | (u64::from(pred_field) << 16)
                            | 7
                            | (u64::from(temporary) << 3)
                            | (u64::from(a) << 8)
                            | (u64::from(b) << 20)
                            | (u64::from(combine_slot) << 39)
                            | (u64::from(ctx.insn.bits(90, 1)) << 42)
                            | (u64::from(combine_op) << 45)
                            | (u64::from(ctx.insn.bits(73, 1)) << 48)
                            | (u64::from(ctx.insn.bits(76, 3)) << 49),
                    );
                    ctx.emit(
                        0x38e8_0000_0007_0000
                            | 239
                            | (239u64 << 8)
                            | (u64::from(temporary_mask) << 20),
                    );
                    ctx.emit(0x38f0_0000_0007_0000 | (253u64 << 8) | (u64::from(mask) << 20));
                }
            }
            0x287 | 0x887 => {
                // USEL, UP0..UP6; preserve ordinary predicates.
                let condition = ctx.insn.bits(87, 3);
                let target = ctx.uniform_register(ctx.dest as u32);
                let a = ctx.uniform_register(ctx.insn.bits(24, 8));
                let b = if opcode == 0x887 {
                    252u32
                } else {
                    ctx.uniform_register(ctx.insn.bits(32, 8))
                };
                if condition > 6
                    || target == u32::MAX
                    || a == u32::MAX
                    || b == u32::MAX
                    || (ctx.insn.words[2] & !0x0780_0000u32) != 0x0800_0000
                {
                    fail_case!("native uniform select mode");
                } else {
                    // The clamp's UISETP may sit a few instructions back, with only non-uniform,
                    // non-branching instructions between and no branch landing between them.
                    let mut compare = index;
                    for back in 1..=8u32 {
                        if back > index {
                            break;
                        }
                        let earlier = code[(index - back) as usize].bits(0, 12);
                        let datapath = earlier & 0x1ff;
                        if earlier == 0x88c {
                            compare = index - back;
                            break;
                        }
                        if (0x080..=0x0bf).contains(&datapath)
                            || (0x1c2..=0x1c4).contains(&datapath)
                            || (0x940..=0x95f).contains(&earlier)
                        {
                            break;
                        }
                    }
                    let target_between = relocations.iter().any(|relocation| {
                        relocation.target > i64::from(compare)
                            && relocation.target <= i64::from(index)
                    });
                    if opcode == 0x887
                        && native_predicate == 7
                        && compare < index
                        && !target_between
                        && ctx.insn.words[1] <= 0x7_ffff
                        && code[compare as usize].bits(12, 4) == 7
                        && code[compare as usize].bits(24, 8) == ctx.insn.bits(24, 8)
                        && code[compare as usize].words[1] == ctx.insn.words[1]
                        && code[compare as usize].words[2] == (0x0bf0_1070 | (condition << 17))
                        && ctx.insn.words[2] == (0x0800_0000 | (condition << 23))
                    {
                        // Preserve the unsigned clamp idiom for indirect-table analysis.
                        ctx.emit(
                            0x3820_0000_0007_0000
                                | u64::from(target)
                                | (u64::from(a) << 8)
                                | (u64::from(ctx.insn.words[1]) << 20)
                                | (7u64 << 39),
                        );
                    } else {
                        if opcode == 0x887 {
                            ctx.emit(
                                OP_MOV32I
                                    | (7u64 << 16)
                                    | 252
                                    | (15u64 << 12)
                                    | (u64::from(ctx.insn.words[1]) << 20),
                            );
                        }
                        let temporary = 6 - condition;
                        let mask = (1u32 << temporary)
                            | if native_predicate != 7 { 1u32 << guard_slot } else { 0 };
                        ctx.emit(
                            0x38e8_0000_0007_0000 | 253 | (255u64 << 8) | (u64::from(mask) << 20),
                        );
                        ctx.emit(0x38f0_0000_0007_0000 | (239u64 << 8) | (u64::from(mask) << 20));
                        let pred_field = (native_predicate & 8)
                            | if native_predicate != 7 { guard_slot } else { 7 };
                        ctx.emit(
                            0x5ca0_0000_0000_0000
                                | (u64::from(pred_field) << 16)
                                | u64::from(target)
                                | (u64::from(a) << 8)
                                | (u64::from(b) << 20)
                                | (u64::from(temporary) << 39)
                                | (u64::from(ctx.insn.bits(90, 1)) << 42),
                        );
                        ctx.emit(0x38f0_0000_0007_0000 | (253u64 << 8) | (u64::from(mask) << 20));
                    }
                }
            }
            0x381 | 0x981 => {
                // LDG.E of 8 to 128 bits, register or uniform 64-bit address.
                let size = ctx.insn.bits(73, 3);
                let scoped_descriptor = opcode == 0x981 && ctx.insn.words[2] == 0x0c1e_bd00;
                // Memory order 7 in bits 77-80 (SM80+) is .STRONG.GPU: coherent load, as LDG.CG.
                let strong_gpu = opcode == 0x981 && ctx.insn.bits(77, 4) == 7;
                let mut address = ctx.insn.bits(24, 8);
                if size > 6
                    || (opcode == 0x381 && ctx.insn.bits(32, 8) != 0)
                    || (size == 5 && (ctx.dest & 1) != 0)
                    || (size == 6 && (ctx.dest & 3) != 0)
                {
                    fail_case!("native global load mode");
                } else {
                    let mut ok = true;
                    if opcode == 0x381 {
                        // Bit 77 (strong/scoped ordering) needs nothing extra from Maxwell LDG.
                        // Bits 64-67 are the load predicate, handled below.
                        if (ctx.insn.words[2] & !0x2e0fu32) != 0x001e_8100
                            || (address & 1) != 0
                            || address >= 246
                        {
                            fail_case!("native global load mode");
                            ok = false;
                        }
                    } else {
                        // The uniform base sits where a register source would (bits 32-37).
                        let uniform_address = if ctx.insn.bits(38, 2) != 0 {
                            u32::MAX
                        } else {
                            ctx.uniform_register(ctx.insn.bits(32, 6))
                        };
                        // desc[URn][Ra.64]: uniform pair is a cache-policy descriptor and Ra is
                        // the whole address.
                        let descriptor_address = scoped_descriptor
                            || (ctx.insn.words[2] & !(0x3fu32 | 0xe00u32)) == 0x0c1e_1100;
                        if (!descriptor_address
                            && (ctx.insn.words[2]
                                & !(0x0400_0000u32
                                    | 0x3fu32
                                    | 0xe00u32
                                    | 0x2000u32
                                    | if strong_gpu { 0x4000 } else { 0 }))
                                != 0x081e_8100)
                            || uniform_address == u32::MAX
                            || (uniform_address & 1) != 0
                        {
                            fail_case!("native global load uniform addressing mode");
                            ok = false;
                        } else if descriptor_address {
                            if (address & 1) != 0 || address >= 246 {
                                fail_case!("native global load register address pair");
                                ok = false;
                            }
                        } else if address == 255 {
                            address = uniform_address;
                        } else if ctx.insn.bits(90, 1) != 0
                            && ((address & 1) != 0 || address >= 246)
                        {
                            fail_case!("native global load register address pair");
                            ok = false;
                        } else {
                            let predicate = ctx.predicate;
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (u64::from(uniform_address) << 8)
                                    | (u64::from(address) << 20)
                                    | (1u64 << 47),
                            );
                            let hi_add = if ctx.insn.bits(90, 1) != 0 { address + 1 } else { 255 };
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 251
                                    | (u64::from(uniform_address + 1) << 8)
                                    | (u64::from(hi_add) << 20)
                                    | (1u64 << 43),
                            );
                            address = 250;
                        }
                    }
                    if ok {
                        if opcode == 0x381 && ctx.insn.bits(64, 4) != 0 {
                            // Load predicate: a false one returns zero without reading memory.
                            // Its index is reverse-encoded (7-P), independently of the exec guard.
                            // Staged in R248+ so zero-fill cannot clobber an aliased address reg.
                            if native_predicate != 7 {
                                relocations.push(Relocation {
                                    output_index: ctx.result.instructions.len() as u32,
                                    target: i64::from(index) + 1,
                                    call: false,
                                    output_target: u32::MAX,
                                });
                                ctx.emit(
                                    0xe240_0000_0000_000f
                                        | (u64::from(native_predicate ^ 8u32) << 16),
                                );
                                ctx.predicate = 7u64 << 16;
                            }
                            let components = if size < 4 { 1u32 } else { 1u32 << (size - 4) };
                            let load_predicate =
                                (7 - ctx.insn.bits(64, 3)) | (ctx.insn.bits(67, 1) << 3);
                            for i in 0..components {
                                ctx.mov_imm(248 + i, 0);
                            }
                            ctx.emit(
                                0xeed0_0000_0000_0000
                                    | (u64::from(load_predicate) << 16)
                                    | 248
                                    | (u64::from(address) << 8)
                                    | (u64::from(ctx.insn.bits(40, 24)) << 20)
                                    | (1u64 << 45)
                                    | (u64::from(size) << 48),
                            );
                            let predicate = ctx.predicate;
                            for i in 0..components {
                                if ctx.dest != 255 {
                                    ctx.emit(
                                        0x5c98_0000_0000_0000
                                            | predicate
                                            | (ctx.dest + u64::from(i))
                                            | (u64::from(248 + i) << 20)
                                            | (15u64 << 39),
                                    );
                                }
                            }
                        } else {
                            let w = ctx.base(0xeed0_0000_0000_0000)
                                | (u64::from(address) << 8)
                                | (u64::from(ctx.insn.bits(40, 24)) << 20)
                                | (1u64 << 45)
                                | (u64::from(scoped_descriptor || strong_gpu) << 46)
                                | (u64::from(size) << 48);
                            ctx.emit(w);
                        }
                    }
                }
            }
            0x980 => {
                // LD.E of 8 to 128 bits, a generic 64-bit address read as a global one.
                let size = ctx.insn.bits(73, 3);
                let uniform = ctx.insn.bits(91, 1) != 0;
                let mut address = ctx.insn.bits(24, 8);
                if writes_memory_windows {
                    fail_case!("native generic load beside local or shared memory");
                } else if size > 6
                    || (size == 5 && (ctx.dest & 1) != 0)
                    || (size == 6 && (ctx.dest & 3) != 0)
                    || (ctx.insn.words[2] & !(0x1fe00u32 | if uniform { 0x0c00_0000 } else { 0 }))
                        != 0x0010_0100
                    || (uniform && ctx.insn.bits(38, 2) != 0)
                {
                    fail_case!("native generic load mode");
                } else {
                    // The register form takes a signed 32-bit offset; the uniform form takes 24 bits.
                    let mut offset = ctx.insn.bits(40, 24);
                    let mut ok = true;
                    if !uniform {
                        let native_offset = ctx.insn.words[1] as i32;
                        if !(-0x80_0000..=0x7f_ffff).contains(&native_offset) {
                            fail_case!("native generic load mode");
                            ok = false;
                        } else {
                            offset = (native_offset as u32) & 0xff_ffff;
                        }
                    }
                    if ok {
                        let address_pair = (address & 1) == 0 && address < 246;
                        if uniform {
                            let uniform_address = ctx.uniform_register(ctx.insn.bits(32, 6));
                            if uniform_address == u32::MAX || (uniform_address & 1) != 0 {
                                fail_case!("native generic load uniform addressing mode");
                                ok = false;
                            } else if address == 255 {
                                address = uniform_address;
                            } else if ctx.insn.bits(90, 1) != 0 && !address_pair {
                                fail_case!("native generic load register address pair");
                                ok = false;
                            } else {
                                let predicate = ctx.predicate;
                                ctx.emit(
                                    0x5c10_0000_0000_0000
                                        | predicate
                                        | 250
                                        | (u64::from(uniform_address) << 8)
                                        | (u64::from(address) << 20)
                                        | (1u64 << 47),
                                );
                                let hi_add =
                                    if ctx.insn.bits(90, 1) != 0 { address + 1 } else { 255 };
                                ctx.emit(
                                    0x5c10_0000_0000_0000
                                        | predicate
                                        | 251
                                        | (u64::from(uniform_address + 1) << 8)
                                        | (u64::from(hi_add) << 20)
                                        | (1u64 << 43),
                                );
                                address = 250;
                            }
                        } else if !address_pair {
                            fail_case!("native generic load register address pair");
                            ok = false;
                        }
                    }
                    if ok {
                        let w = ctx.base(0xeed0_0000_0000_0000)
                            | (u64::from(address) << 8)
                            | (u64::from(offset) << 20)
                            | (1u64 << 45)
                            | (u64::from(ctx.insn.bits(77, 4) == 7) << 46)
                            | (u64::from(size) << 48);
                        ctx.emit(w);
                    }
                }
            }
            0x386 | 0x986 => {
                // Global store of 8 to 128 bits, 64-bit address.
                let mut data = ctx.insn.bits(32, 8);
                let size = ctx.insn.bits(73, 3);
                let data_count = if size < 4 { 1u32 } else { 1u32 << (size - 4) };
                if size > 6
                    || (data != 255
                        && ((size == 5 && (data & 1) != 0)
                            || (size == 6 && (data & 3) != 0)
                            || data + data_count > 246))
                {
                    fail_case!("native global store size");
                } else {
                    // Zeros wider than one register are stored from zeroed scratch registers
                    // (R248-R251 for 128-bit, R250-R251 for 64-bit); build any combined address
                    // in R246-R247 instead of R250-R251.
                    let mut address_temp = 250u32;
                    if data == 255 && size > 4 {
                        data = if size == 6 { 248 } else { 250 };
                        for i in 0..(1u32 << (size - 4)) {
                            ctx.mov_imm(data + i, 0);
                        }
                        address_temp = 246;
                    }
                    let mut address = ctx.insn.bits(24, 8);
                    let extended = ctx.insn.bits(72, 1) != 0;
                    let mut ok = true;
                    if opcode == 0x986 {
                        let uniform_address = ctx.uniform_register(ctx.insn.bits(64, 6));
                        let descriptor_address =
                            (ctx.insn.words[2] & !(0x3fu32 | 0xe00u32)) == 0x0c10_1100;
                        if (!descriptor_address
                            && (ctx.insn.words[2] & !(0x0400_0000u32 | 0x3fu32 | 0xe00u32))
                                != 0x0810_a100)
                            || uniform_address == u32::MAX
                            || (uniform_address & 1) != 0
                            || !extended
                        {
                            fail_case!("native global store uniform addressing mode");
                            ok = false;
                        } else if descriptor_address {
                            if (address & 1) != 0 || address >= 246 {
                                fail_case!("native global store register address pair");
                                ok = false;
                            }
                        } else if address == 255 {
                            address = uniform_address;
                        } else if ctx.insn.bits(90, 1) != 0
                            && ((address & 1) != 0 || address >= 254)
                        {
                            fail_case!("native global store register address pair");
                            ok = false;
                        } else {
                            let predicate = ctx.predicate;
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | u64::from(address_temp)
                                    | (u64::from(uniform_address) << 8)
                                    | (u64::from(address) << 20)
                                    | (1u64 << 47),
                            );
                            let hi_add = if ctx.insn.bits(90, 1) != 0 { address + 1 } else { 255 };
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | u64::from(address_temp + 1)
                                    | (u64::from(uniform_address + 1) << 8)
                                    | (u64::from(hi_add) << 20)
                                    | (1u64 << 43),
                            );
                            address = address_temp;
                        }
                    } else if (ctx.insn.words[2] & !0xe00u32) != 0x0010_a100 {
                        fail_case!("native global store register addressing mode");
                        ok = false;
                    }
                    if ok {
                        let predicate = ctx.predicate;
                        ctx.emit(
                            0xeed8_0000_0000_0000
                                | predicate
                                | u64::from(data)
                                | (u64::from(address) << 8)
                                | (u64::from(ctx.insn.bits(40, 24)) << 20)
                                | (u64::from(extended) << 45)
                                | (u64::from(size) << 48),
                        );
                    }
                }
            }
            0x95b => {
                // Fragment discard; execution predicate is preserved.
                if ctx.insn.words[1] != 0 || ctx.insn.words[2] != 0x0380_0000 {
                    fail_case!("native fragment discard mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(0xe330_0000_0000_000f | predicate);
                }
            }
            0x311 => {
                // F2I.FTZ.U64.TRUNC, register source, destination pair.
                if ctx.insn.words[2] != 0x0021_d800
                    || (ctx.insn.words[1] & !0xffu32) != 0
                    || ctx.insn.bits(24, 8) != 0
                    || (ctx.dest & 1) != 0
                    || ctx.dest >= 246
                {
                    fail_case!("native unsigned 64-bit float conversion mode");
                } else {
                    let w = ctx.base(0x5cb0_0000_0000_0000)
                        | (3u64 << 8)
                        | (2u64 << 10)
                        | (u64::from(ctx.insn.bits(32, 8)) << 20)
                        | (3u64 << 39)
                        | (1u64 << 44);
                    ctx.emit(w);
                }
            }
            0x312 => {
                // I2F.{F32,F64}.(U|S)64, register pair source; sign (74) and rounding (78-79) as Maxwell's.
                let float_format = ctx.insn.bits(75, 2);
                let limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                if (ctx.insn.words[2] & !0xcc00u32) != 0x0030_1000
                    || (ctx.insn.words[1] & !0xffu32) != 0
                    || ctx.insn.bits(24, 8) != 0
                    || (ctx.insn.bits(32, 8) & 1) != 0
                    || ctx.insn.bits(32, 8) >= 254
                    || (float_format == 3 && ((ctx.dest & 1) != 0 || (ctx.dest as u32) + 2 > limit))
                {
                    fail_case!("native 64-bit integer-to-float mode");
                } else {
                    let w = ctx.base(0x5cb8_0000_0000_0000)
                        | (u64::from(float_format) << 8)
                        | (3u64 << 10)
                        | (u64::from(ctx.insn.bits(74, 1)) << 13)
                        | (u64::from(ctx.insn.bits(32, 8)) << 20)
                        | (u64::from(ctx.insn.bits(78, 2)) << 39);
                    ctx.emit(w);
                }
            }
            0x243 => {
                // F2IP.U8.F32 Rd, Ra, Rb, RZ: Rb's byte in bits 0-7 and Ra's in bits 8-15.
                if (ctx.insn.words[1] & !0xffu32) != 0
                    || (ctx.insn.words[2] != 0x0000_c4ff && ctx.insn.words[2] != 0x0000_04ff)
                {
                    fail_case!("native packed float-to-byte mode");
                } else if ctx.insn.bits(24, 8) != 255 || ctx.insn.words[2] == 0x0000_04ff {
                    let predicate = ctx.predicate;
                    let rounding = ctx.insn.bits(78, 2);
                    let to_byte = |ctx: &mut LoweringCtx<'_>, source: u32, target: u32| {
                        ctx.emit(
                            0x5800_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (u64::from(source) << 8)
                                | (u64::from(source) << 20)
                                | (7u64 << 39)
                                | (7u64 << 48),
                        );
                        ctx.emit(
                            0x5c40_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (u64::from(source) << 8)
                                | (u64::from(target) << 20)
                                | (7u64 << 48),
                        );
                        ctx.mov_imm(252, 0);
                        ctx.emit(
                            0x5c60_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (u64::from(target) << 8)
                                | (252u64 << 20)
                                | (15u64 << 39),
                        );
                        ctx.mov_imm(252, 0x437f_0000);
                        ctx.emit(
                            0x5c60_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (u64::from(target) << 8)
                                | (252u64 << 20)
                                | (7u64 << 39),
                        );
                        ctx.emit(
                            0x5cb0_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (2u64 << 8)
                                | (2u64 << 10)
                                | (u64::from(target) << 20)
                                | (u64::from(rounding) << 39),
                        );
                    };
                    let rb = ctx.insn.bits(32, 8);
                    to_byte(&mut ctx, rb, 250);
                    if ctx.insn.bits(24, 8) == 255 {
                        let w = ctx.base(0x5c98_0000_0000_0000) | (15u64 << 39) | (250u64 << 20);
                        ctx.emit(w);
                    } else {
                        let ra = ctx.insn.bits(24, 8);
                        to_byte(&mut ctx, ra, 251);
                        let w = ctx.base(0x5c18_0000_0000_0000)
                            | (251u64 << 8)
                            | (250u64 << 20)
                            | (8u64 << 39);
                        ctx.emit(w);
                    }
                } else {
                    ctx.insn.words[0] &= 0x00ff_ffff;
                    ctx.insn.words[2] = 0x0021_e000;
                    if let Err(err) = ctx.lower_f2i(0x305) {
                        fail_case!(err);
                    }
                }
            }
            0x305 | 0xb05 | 0xd05 => {
                // F2I NTZ, register/constant-buffer/uniform source.
                if let Err(err) = ctx.lower_f2i(opcode) {
                    fail_case!(err);
                }
            }
            0xb6f | 0x370 | 0xf6f => {
                // TXQ texture dimensions (0x370: TXQ.B, 0xf6f: uniform handle).
                let uniform_handle = opcode == 0xf6f;
                let bindless = opcode != 0xb6f;
                let handle = if uniform_handle {
                    ctx.uniform_register(ctx.insn.bits(40, 6))
                } else {
                    255u32
                };
                let binding = ctx.bank();
                let mask = ctx.insn.bits(72, 4);
                let components = mask.count_ones();
                let second_dest = ctx.insn.bits(64, 8);
                let direct = second_dest == 255;
                if ctx.insn.bits(59, 5) != u32::from(opcode == 0x370)
                    || mask == 0
                    || (direct && components > 2)
                    || ctx.insn.bits(76, 14) != 0
                    || ctx.insn.bits(91, 1) != u32::from(uniform_handle)
                    || (!bindless && (binding >= 18 || !ctx.tex_word_in_range()))
                    || (opcode == 0x370
                        && (ctx.insn.bits(32, 27) != 0 || ctx.insn.bits(24, 8) >= 245))
                    || (uniform_handle
                        && (handle == u32::MAX
                            || handle >= 246
                            || ctx.insn.bits(32, 8) != 0
                            || ctx.insn.bits(46, 13) != 0))
                    || (!direct && (second_dest >= 245 || ctx.dest >= 245))
                    || (direct && components == 2 && (ctx.dest & 1) != 0)
                    || ctx.dest >= 254
                {
                    fail_case!("native texture dimension query mode");
                } else {
                    let second_buffer = !bindless && !ctx.bind_texture_buffer(binding);
                    let txq_b = bindless || second_buffer;
                    let predicate = ctx.predicate;
                    if uniform_handle {
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | 253
                                | (15u64 << 39)
                                | (u64::from(ctx.insn.bits(24, 8)) << 20),
                        );
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | 252
                                | (15u64 << 39)
                                | (u64::from(handle) << 20),
                        );
                    } else if second_buffer {
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | 253
                                | (15u64 << 39)
                                | (u64::from(ctx.insn.bits(24, 8)) << 20),
                        );
                        let tex_off = ctx.tex_word_offset();
                        ctx.emit(
                            0x4c98_0000_0007_0000
                                | 252
                                | (15u64 << 39)
                                | (u64::from(tex_off) << 20)
                                | (u64::from(binding) << 34),
                        );
                    }
                    let src_reg =
                        if uniform_handle || second_buffer { 252u32 } else { ctx.insn.bits(24, 8) };
                    let tex_off = if txq_b { 0u32 } else { ctx.tex_word_offset() };
                    ctx.emit(
                        (if txq_b { 0xdf50_0000_0000_0000u64 } else { 0xdf48_0000_0000_0000u64 })
                            | predicate
                            | (if direct { ctx.dest } else { 250 })
                            | (u64::from(src_reg) << 8)
                            | (1u64 << 22)
                            | (u64::from(mask) << 31)
                            | (u64::from(tex_off) << 36)
                            | (u64::from(ctx.insn.bits(90, 1)) << 49),
                    );
                    if !direct {
                        for i in 0..components {
                            let target = if i < 2 {
                                if ctx.dest == 255 { 255u32 } else { (ctx.dest as u32) + i }
                            } else {
                                second_dest + (i - 2)
                            };
                            if target != 255 {
                                ctx.emit(
                                    0x5c98_0000_0000_0000
                                        | predicate
                                        | u64::from(target)
                                        | (15u64 << 39)
                                        | (u64::from(250 + i) << 20),
                                );
                            }
                        }
                    }
                }
            }
            0xb66 => {
                // TLD.SCR, direct texel fetch at level zero (.LZ) or a given level (.LL).
                let mut mask = ctx.insn.bits(72, 4);
                let level = ctx.insn.bits(87, 3) == 3;
                let offsets = ctx.insn.bits(76, 1) != 0;
                let half = ctx.insn.bits(79, 1) != 0;
                let dimension = ctx.insn.bits(61, 3);
                let array = dimension == 5;
                let volume = dimension == 2;
                let source_a = ctx.insn.bits(24, 8);
                let mut source_b = ctx.insn.bits(32, 8);
                let mut second_dest = ctx.insn.bits(64, 8);
                // TLDS has no single-register G+B or R+B swizzle: fetch alpha too into R246.
                if second_dest == 255 && (mask == 5 || mask == 6) {
                    mask |= 8;
                    second_dest = 246;
                }
                let split = second_dest != 255;
                const RG_MASKS: [u32; 8] = [1, 2, 4, 8, 3, 9, 10, 12];
                const RGBA_MASKS: [u32; 5] = [7, 11, 13, 14, 15];
                let mut swizzle = u32::MAX;
                if split {
                    for (i, &m) in RGBA_MASKS.iter().enumerate() {
                        if m == mask {
                            swizzle = i as u32;
                        }
                    }
                } else {
                    for (i, &m) in RG_MASKS.iter().enumerate() {
                        if m == mask {
                            swizzle = i as u32;
                        }
                    }
                }
                if ctx.insn.bits(60, 1) == 0
                    || (dimension != 0 && dimension != 1 && !array && !volume)
                    || swizzle == u32::MAX
                    || (ctx.insn.bits(76, 5) & !0x9u32) != 0
                    || (half && array && level)
                    || (offsets
                        && (dimension != 1
                            || (source_a & 1) != 0
                            || source_a >= 254
                            || source_b == 255
                            || (level && ((source_b & 1) != 0 || source_b >= 254))))
                    || ctx.insn.bits(81, 3) != 7
                    || (ctx.insn.bits(87, 3) != 1 && !level)
                    || (level && volume)
                    || (level && dimension == 1 && ((source_a & 1) != 0 || source_a >= 254))
                    || (level && array && ((source_b & 1) != 0 || source_b >= 254))
                    || ctx.insn.bits(59, 1) != 0
                    || !ctx.tex_word_in_range()
                    || ctx.bank() >= 18
                    || ctx.dest == 255
                    || (!half
                        && (mask & (mask - 1)) != 0
                        && ((ctx.dest & 1) != 0 || ctx.dest >= 254))
                    || (!half
                        && split
                        && mask == 15
                        && ((second_dest & 1) != 0 || second_dest >= 254))
                    || (array && ((source_a & 1) != 0 || source_a >= 249))
                    || (volume && ((source_a & 1) != 0 || source_a >= 254))
                {
                    fail_case!("native texel fetch mode or descriptor binding");
                } else {
                    let binding = ctx.bank();
                    let descriptor_offset = ctx.tex_word_offset();
                    let predicate = ctx.predicate;
                    if !ctx.bind_texture_buffer(binding) {
                        if level || offsets || half {
                            fail_case!("native texture descriptor buffer conflict");
                        } else {
                            // A second descriptor buffer: TLD.B (LZ) with coordinates in R250..
                            // and handle loaded from that buffer in R253.
                            let copy = |ctx: &mut LoweringCtx<'_>, target: u32, source: u32| {
                                ctx.emit(
                                    0x5c98_0000_0000_0000
                                        | predicate
                                        | u64::from(target)
                                        | (15u64 << 39)
                                        | (u64::from(source) << 20),
                                );
                            };
                            copy(&mut ctx, 250, source_a);
                            if array || volume {
                                copy(&mut ctx, 251, source_a + 1);
                            }
                            if dimension != 0 {
                                copy(&mut ctx, if array || volume { 252 } else { 251 }, source_b);
                            }
                            ctx.emit(
                                0x4c98_0000_0007_0000
                                    | 253
                                    | (15u64 << 39)
                                    | (u64::from(descriptor_offset) << 20)
                                    | (u64::from(binding) << 34),
                            );
                            let dim_code = if array {
                                3u32
                            } else if volume {
                                4
                            } else if dimension == 0 {
                                0
                            } else {
                                2
                            };
                            ctx.emit(
                                0xdd00_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (250u64 << 8)
                                    | (253u64 << 20)
                                    | (u64::from(dim_code) << 28)
                                    | (u64::from(mask) << 31)
                                    | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                    | (7u64 << 51),
                            );
                            let components = mask.count_ones();
                            let dest_u32 = ctx.dest as u32;
                            for i in 0..components {
                                let dst_r = if i < 2 || !split {
                                    dest_u32 + i
                                } else {
                                    second_dest + (i - 2)
                                };
                                copy(&mut ctx, dst_r, 250 + i);
                            }
                        }
                    } else if array && level {
                        // TLDS has no array form with a level: lower via TLD.
                        for i in 0..2u32 {
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | u64::from(250 + i)
                                    | (15u64 << 39)
                                    | (u64::from(source_a + i) << 20),
                            );
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | u64::from(252 + i)
                                    | (15u64 << 39)
                                    | (u64::from(source_b + i) << 20),
                            );
                        }
                        ctx.emit(
                            0xdc00_0000_0000_0000
                                | predicate
                                | 246
                                | (250u64 << 8)
                                | (253u64 << 20)
                                | (3u64 << 28)
                                | (u64::from(mask) << 31)
                                | (u64::from(descriptor_offset) << 36)
                                | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                | (7u64 << 51)
                                | (1u64 << 55),
                        );
                        let components = mask.count_ones();
                        let dest_u32 = ctx.dest as u32;
                        for i in 0..components {
                            let target =
                                if !split || i < 2 { dest_u32 + i } else { second_dest + (i - 2) };
                            if target != 255 && (split || i < 2) {
                                ctx.emit(
                                    0x5c98_0000_0000_0000
                                        | predicate
                                        | u64::from(target)
                                        | (15u64 << 39)
                                        | (u64::from(246 + i) << 20),
                                );
                            }
                        }
                    } else {
                        if array {
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (15u64 << 39)
                                    | (u64::from(source_a + 1) << 20),
                            );
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | 251
                                    | (15u64 << 39)
                                    | (u64::from(source_b) << 20),
                            );
                            source_b = 250;
                        }
                        let mode_bits = if offsets {
                            if level { 12u32 } else { 4 }
                        } else if array {
                            8
                        } else if volume {
                            7
                        } else if dimension == 0 {
                            if level { 1 } else { 0 }
                        } else if level {
                            5
                        } else {
                            2
                        };
                        ctx.emit(
                            (0xda00_0000_0000_0000 & !(u64::from(half) << 59))
                                | predicate
                                | ctx.dest
                                | (u64::from(source_a) << 8)
                                | (u64::from(source_b) << 20)
                                | (u64::from(second_dest) << 28)
                                | (u64::from(descriptor_offset) << 36)
                                | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                | (u64::from(swizzle) << 50)
                                | (u64::from(mode_bits) << 53),
                        );
                    }
                }
            }
            0x367 => {
                // TLD.B at level zero (.LZ) or a given level (.LL), the handle in a register.
                const COORDINATE_COUNT: [u32; 8] = [1, 2, 3, 0, 0, 3, 0, 0];
                const MAXWELL_TYPE: [u32; 8] = [0, 2, 4, 0, 0, 3, 0, 0];
                let mask = ctx.insn.bits(72, 4);
                let second_dest = ctx.insn.bits(64, 8);
                let source_a = ctx.insn.bits(24, 8);
                let source_b = ctx.insn.bits(32, 8);
                let dimension = ctx.insn.bits(61, 3);
                let coordinates = COORDINATE_COUNT[dimension as usize];
                let level = ctx.insn.bits(87, 3) == 3;
                let count = coordinates + 1 + u32::from(level);
                let in_a = count.div_ceil(2);
                let components = mask.count_ones();
                let split = second_dest != 255;
                let limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let dest_u32 = ctx.dest as u32;
                if coordinates == 0
                    || count > 4
                    || ctx.insn.bits(59, 1) == 0
                    || ctx.insn.bits(60, 1) == 0
                    || ctx.insn.bits(40, 19) != 0
                    || ctx.insn.bits(76, 5) != 0
                    || ctx.insn.bits(81, 3) != 7
                    || (ctx.insn.bits(87, 3) != 1 && !level)
                    || ctx.insn.bits(91, 1) != 0
                    || mask == 0
                    || source_a == 255
                    || source_a + in_a > limit
                    || source_b == 255
                    || source_b + (count - in_a) > limit
                    || (uses_uniform_bank
                        && dest_u32 != 255
                        && dest_u32 + (if split { components.min(2) } else { components }) > limit)
                    || (uses_uniform_bank
                        && split
                        && components > 2
                        && second_dest + components - 2 > limit)
                {
                    fail_case!("native bindless texel fetch mode");
                } else {
                    let value = |i: u32| -> u32 {
                        if i < in_a { source_a + i } else { source_b + (i - in_a) }
                    };
                    let predicate = ctx.predicate;
                    let copy = |ctx: &mut LoweringCtx<'_>, target: u32, source: u32| {
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (15u64 << 39)
                                | (u64::from(source) << 20),
                        );
                    };
                    for i in 0..coordinates {
                        copy(&mut ctx, 250 + i, value(i));
                    }
                    copy(&mut ctx, 246, value(coordinates));
                    if level {
                        copy(&mut ctx, 247, value(coordinates + 1));
                    }
                    ctx.emit(
                        0xdd00_0000_0000_0000
                            | predicate
                            | 250
                            | (250u64 << 8)
                            | (246u64 << 20)
                            | (u64::from(MAXWELL_TYPE[dimension as usize]) << 28)
                            | (u64::from(mask) << 31)
                            | (u64::from(ctx.insn.bits(90, 1)) << 49)
                            | (7u64 << 51)
                            | (u64::from(level) << 55),
                    );
                    for i in 0..components {
                        let target = if !split || i < 2 {
                            if dest_u32 == 255 { 255 } else { dest_u32 + i }
                        } else {
                            second_dest + (i - 2)
                        };
                        if target != 255 {
                            copy(&mut ctx, target, 250 + i);
                        }
                    }
                }
            }
            0xf66 => {
                // TLD.SCR.LZ with the handle in a uniform register (bit 91).
                let handle = ctx.uniform_register(ctx.insn.bits(40, 6));
                let mask = ctx.insn.bits(72, 4);
                let second_dest = ctx.insn.bits(64, 8);
                let source_a = ctx.insn.bits(24, 8);
                let source_b = ctx.insn.bits(32, 8);
                let dimension = ctx.insn.bits(61, 3);
                let array = dimension == 5;
                let volume = dimension == 2;
                let multisample = ctx.insn.bits(78, 1) != 0;
                let split = second_dest != 255;
                let components = mask.count_ones();
                let dest_u32 = ctx.dest as u32;
                if handle == u32::MAX
                    || handle >= 246
                    || ctx.insn.bits(46, 13) != 0
                    || ctx.insn.bits(91, 1) == 0
                    || ctx.insn.bits(60, 1) == 0
                    || ctx.insn.bits(59, 1) != 0
                    || (ctx.insn.bits(76, 5) & !4u32) != 0
                    || (multisample && (dimension != 1 || source_b >= high_uniform_base))
                    || ctx.insn.bits(81, 3) != 7
                    || ctx.insn.bits(87, 3) != 1
                    || (dimension != 0 && dimension != 1 && !array && !volume)
                    || mask == 0
                    || ((array || volume || multisample) && source_a + 1 >= high_uniform_base)
                    || (dest_u32 != 255
                        && dest_u32 + (if split { components.min(2) } else { components })
                            > high_uniform_base)
                    || (split && components > 2 && second_dest + components - 2 > high_uniform_base)
                {
                    fail_case!("native bindless texel fetch mode");
                } else {
                    let predicate = ctx.predicate;
                    let copy = |ctx: &mut LoweringCtx<'_>, target: u32, source: u32| {
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (15u64 << 39)
                                | (u64::from(source) << 20),
                        );
                    };
                    copy(&mut ctx, 250, source_a);
                    if array || volume || multisample {
                        copy(&mut ctx, 251, source_a + 1);
                    }
                    if multisample {
                        copy(&mut ctx, 247, source_b);
                    } else if dimension != 0 {
                        copy(&mut ctx, if array || volume { 252 } else { 251 }, source_b);
                    }
                    copy(&mut ctx, 246, handle);
                    let dim_code = if array {
                        3u32
                    } else if volume {
                        4
                    } else if dimension == 0 {
                        0
                    } else {
                        2
                    };
                    ctx.emit(
                        0xdd00_0000_0000_0000
                            | predicate
                            | 250
                            | (250u64 << 8)
                            | (246u64 << 20)
                            | (u64::from(dim_code) << 28)
                            | (u64::from(mask) << 31)
                            | (u64::from(ctx.insn.bits(90, 1)) << 49)
                            | (u64::from(multisample) << 50)
                            | (7u64 << 51),
                    );
                    for i in 0..components {
                        let target = if !split || i < 2 {
                            if dest_u32 == 255 { 255 } else { dest_u32 + i }
                        } else {
                            second_dest + (i - 2)
                        };
                        if target != 255 {
                            copy(&mut ctx, target, 250 + i);
                        }
                    }
                }
            }
            0x91a => {
                // DEPBAR.LE SBn, count, {list}: scoreboard wait.
                let scoreboard = ctx.insn.words[1] & !0xfffu32;
                if ctx.insn.words[0] != 0x791a
                    || (ctx.insn.words[1] & !0x7fffu32) != 0x8000
                    || ctx.insn.words[2] != 0
                {
                    fail_case!("native dependency barrier mode");
                } else if uses_async_copy && scoreboard == 0x8000 {
                    // MEMBAR.CTA
                    let predicate = ctx.predicate;
                    ctx.emit(0xef98_0000_0000_0000 | predicate);
                }
            }
            0x9af => {
                // LDGDEPBAR: commit a copy group (copies are already synchronous).
                if ctx.insn.words[0] != 0x79af || ctx.insn.words[1] != 0 || ctx.insn.words[2] != 0 {
                    fail_case!("native copy-group commit mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(0xef98_0000_0000_0000 | predicate);
                }
            }
            0xb69 | 0xf69 | 0x36a => {
                // TMML (LOD query), 1D/2D/3D/CUBE. Results are 8.8 fixed point, as on Maxwell.
                let bindless = opcode != 0xb69;
                let handle = if opcode == 0xf69 {
                    ctx.uniform_register(ctx.insn.bits(40, 6))
                } else if opcode == 0x36a {
                    ctx.insn.bits(32, 8)
                } else {
                    255u32
                };
                let mask = ctx.insn.bits(72, 4);
                let second_dest = ctx.insn.bits(64, 8);
                let source_a = ctx.insn.bits(24, 8);
                let source_b = ctx.insn.bits(32, 8);
                let binding = ctx.bank();
                let dimension = ctx.insn.bits(61, 3);
                const COORDINATE_COUNT: [u32; 4] = [1, 2, 3, 3];
                let coordinates =
                    if dimension < 4 { COORDINATE_COUNT[dimension as usize] } else { 0 };
                let in_a = if source_b == 255 || opcode == 0x36a {
                    coordinates
                } else {
                    coordinates.div_ceil(2)
                };
                if coordinates == 0
                    || ctx.insn.bits(76, 4) != 0
                    || ctx.insn.bits(80, 10) != 0
                    || mask == 0
                    || ctx.insn.bits(59, 1) != u32::from(opcode == 0x36a)
                    || source_a + in_a > 246
                    || (in_a < coordinates && source_b + (coordinates - in_a) > 246)
                    || (opcode == 0xf69
                        && (handle >= 246
                            || ctx.insn.bits(46, 13) != 0
                            || ctx.insn.bits(91, 1) == 0))
                    || (opcode == 0x36a
                        && (handle >= 246
                            || ctx.insn.bits(40, 19) != 0
                            || ctx.insn.bits(91, 1) != 0))
                    || (!bindless
                        && (!ctx.tex_word_in_range()
                            || binding >= 18
                            || (ctx.result.required_texture_buffer != u32::MAX
                                && ctx.result.required_texture_buffer != binding)))
                {
                    fail_case!("native texture LOD query mode");
                } else {
                    if !bindless {
                        ctx.result.required_texture_buffer = binding;
                    }
                    let predicate = ctx.predicate;
                    for i in 0..coordinates {
                        let src = if i < in_a { source_a + i } else { source_b + (i - in_a) };
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | u64::from(250 + i)
                                | (15u64 << 39)
                                | (u64::from(src) << 20),
                        );
                    }
                    if bindless {
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | 246
                                | (15u64 << 39)
                                | (u64::from(handle) << 20),
                        );
                    }
                    let tex_off = if bindless { 0u32 } else { ctx.tex_word_offset() };
                    ctx.emit(
                        (if bindless {
                            0xdf60_0000_0000_0000u64
                        } else {
                            0xdf58_0000_0000_0000u64
                        }) | predicate
                            | 250
                            | (250u64 << 8)
                            | (u64::from(if bindless { 246u32 } else { 255 }) << 20)
                            | (u64::from(dimension * 2) << 28)
                            | (u64::from(mask) << 31)
                            | (u64::from(tex_off) << 36)
                            | (u64::from(ctx.insn.bits(90, 1)) << 49),
                    );
                    let components = mask.count_ones();
                    let split = second_dest != 255;
                    let dest_u32 = ctx.dest as u32;
                    for i in 0..components {
                        let target = if !split || i < 2 {
                            if dest_u32 == 255 { 255 } else { dest_u32 + i }
                        } else {
                            second_dest + (i - 2)
                        };
                        if target != 255 {
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | u64::from(target)
                                    | (15u64 << 39)
                                    | (u64::from(250 + i) << 20),
                            );
                        }
                    }
                }
            }
            0x364 => {
                // TLD4.B (gather) with handle in a register: packed 2D (x, y | handle).
                let mask = ctx.insn.bits(72, 4);
                let second_dest = ctx.insn.bits(64, 8);
                let source_a = ctx.insn.bits(24, 8);
                let source_b = ctx.insn.bits(32, 8);
                let limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let components = mask.count_ones();
                let split = second_dest != 255;
                let low_count = if split { components.min(2) } else { components };
                let dest_u32 = ctx.dest as u32;
                if ctx.insn.bits(40, 19) != 0
                    || ctx.insn.bits(59, 1) == 0
                    || ctx.insn.bits(60, 1) == 0
                    || ctx.insn.bits(61, 3) != 1
                    || ctx.insn.bits(76, 5) != 0
                    || ctx.insn.bits(81, 3) != 7
                    || ctx.insn.bits(89, 1) != 0
                    || ctx.insn.bits(91, 1) != 0
                    || mask == 0
                    || source_a == 255
                    || source_a + 2 > limit
                    || source_b >= limit
                    || (dest_u32 != 255 && dest_u32 + low_count > limit)
                    || (split && (components <= 2 || second_dest + components - 2 > limit))
                {
                    fail_case!("native bindless texture gather mode");
                } else {
                    let predicate = ctx.predicate;
                    let copy = |ctx: &mut LoweringCtx<'_>, target: u32, source: u32| {
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | u64::from(target)
                                | (15u64 << 39)
                                | (u64::from(source) << 20),
                        );
                    };
                    copy(&mut ctx, 250, source_a);
                    copy(&mut ctx, 251, source_a + 1);
                    copy(&mut ctx, 246, source_b);
                    // Maxwell TLD4.B: handle in Rb, component at 38.
                    ctx.emit(
                        0xdec0_0000_0000_0000
                            | predicate
                            | 250
                            | (250u64 << 8)
                            | (246u64 << 20)
                            | (2u64 << 28)
                            | (u64::from(mask) << 31)
                            | (u64::from(ctx.insn.bits(87, 2)) << 38)
                            | (u64::from(ctx.insn.bits(90, 1)) << 49)
                            | (7u64 << 51),
                    );
                    for i in 0..components {
                        let target = if !split || i < 2 {
                            if dest_u32 == 255 { 255 } else { dest_u32 + i }
                        } else {
                            second_dest + (i - 2)
                        };
                        if target != 255 {
                            copy(&mut ctx, target, 250 + i);
                        }
                    }
                }
            }
            0xb63 | 0xf63 => {
                // TLD4 (gather); component at bits 87-88.
                // 0xf63: handle in a uniform register (bit 91), Maxwell TLD4.B with handle in Rb.
                let bindless = opcode == 0xf63;
                let handle =
                    if bindless { ctx.uniform_register(ctx.insn.bits(40, 6)) } else { 255u32 };
                let mask = ctx.insn.bits(72, 4);
                let second_dest = ctx.insn.bits(64, 8);
                let source_a = ctx.insn.bits(24, 8);
                let source_b = ctx.insn.bits(32, 8);
                let binding = ctx.bank();
                let descriptor_offset = ctx.tex_word_offset();
                let offsets = ctx.insn.bits(76, 1) != 0;
                let per_tap = ctx.insn.bits(76, 2) == 2;
                let depth = ctx.insn.bits(78, 1) != 0;
                let half = ctx.insn.bits(79, 1) != 0;
                let register_limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let array = ctx.insn.bits(61, 3) == 5;
                let dest_u32 = ctx.dest as u32;
                let mut ok = true;
                if bindless && array {
                    let count = mask.count_ones();
                    let first_count = if second_dest == 255 { count } else { count.min(2) };
                    let second_count = count - first_count;
                    if ctx.insn.bits(60, 1) == 0
                        || (ctx.insn.words[2] & !0x0580_0fffu32) != 0x081e_0000
                        || source_a + 2 > register_limit
                        || source_b >= register_limit
                        || (dest_u32 != 255 && dest_u32 + first_count > register_limit)
                        || (second_dest != 255 && second_dest + second_count > register_limit)
                        || (dest_u32 != 255
                            && second_dest != 255
                            && second_count != 0
                            && second_dest < dest_u32 + first_count
                            && dest_u32 < second_dest + second_count)
                        || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    {
                        fail_case!("native uniform array texture gather mode");
                        ok = false;
                    }
                }
                if ok
                    && ((ctx.insn.bits(61, 3) != 1 && !array)
                        || (ctx.insn.bits(77, 1) != 0 && !per_tap)
                        || ctx.insn.bits(81, 3) != 7
                        || ctx.insn.bits(59, 1) != 0
                        || (depth
                            && (bindless
                                || offsets
                                || per_tap
                                || half
                                || ctx.insn.bits(60, 1) == 0
                                || ctx.insn.bits(80, 1) != 0
                                || ctx.insn.bits(91, 1) != 0
                                || (source_a != 255 && source_a + 2 > register_limit)
                                || (source_b != 255 && source_b >= register_limit)))
                        || (array
                            && !bindless
                            && (ctx.insn.bits(60, 1) == 0
                                || (ctx.insn.words[2] & !0x0580_40ffu32) != 0x001e_0f00
                                || source_a + 2 > register_limit
                                || source_b + (if depth { 2u32 } else { 1 }) > register_limit
                                || dest_u32 + 2 > register_limit
                                || second_dest + 2 > register_limit
                                || (second_dest < dest_u32 + 2 && dest_u32 < second_dest + 2)
                                || (ctx.insn.words[3] & 0xc000_01ff) != 0))
                        || (half
                            && (bindless
                                || offsets
                                || ctx.insn.bits(60, 1) == 0
                                || ctx.insn.bits(80, 1) != 0
                                || ctx.insn.bits(91, 1) != 0
                                || (source_b != 255 && source_b >= register_limit)
                                || dest_u32 >= register_limit
                                || (mask.count_ones() > 2 && second_dest >= register_limit)))
                        || (offsets
                            && ((bindless
                                && (array
                                    || source_a + 2 > register_limit
                                    || source_b >= register_limit))
                                || source_b == 255
                                || (source_a != 255 && source_a >= 245)))
                        || (per_tap
                            && (bindless
                                || depth
                                || ctx.insn.bits(80, 1) != 0
                                || ctx.insn.bits(91, 1) != 0))
                        || ctx.insn.bits(89, 1) != 0
                        || mask == 0
                        || (if bindless {
                            handle >= 246 || ctx.insn.bits(46, 13) != 0 || ctx.insn.bits(91, 1) == 0
                        } else {
                            !ctx.tex_word_in_range() || binding >= 18
                        }))
                {
                    fail_case!("native texture gather mode");
                    ok = false;
                }
                if ok {
                    let second_buffer = !bindless && !ctx.bind_texture_buffer(binding);
                    if per_tap {
                        if ctx.insn.bits(60, 1) == 0
                            || mask != 15
                            || source_a + 1 >= register_limit
                            || source_b + 1 >= register_limit
                            || (dest_u32 != 255 && dest_u32 + 1 >= register_limit)
                            || (second_dest != 255 && second_dest + 1 >= register_limit)
                        {
                            fail_case!("native per-tap gather operands");
                            ok = false;
                        } else if !bounded_control {
                            fail_case!("native per-tap gather control-flow proof");
                            ok = false;
                        } else {
                            let mut packed_offsets: [Option<u32>; 2] = [None, None];
                            let mut imad_offsets = false;
                            let mut predicate_clobbered = false;
                            let mut cursor = index;
                            while cursor > 0
                                && (packed_offsets[0].is_none() || packed_offsets[1].is_none())
                            {
                                if control_entries[cursor as usize] {
                                    fail_case!("native per-tap gather control-flow proof");
                                    ok = false;
                                    break;
                                }
                                cursor -= 1;
                                let definition = &code[cursor as usize];
                                if definition.bits(12, 4) == 15 {
                                    continue;
                                }
                                let op = definition.bits(0, 12);
                                let target = definition.bits(16, 8);
                                if op == 0xf55 || op == 0xf56 {
                                    continue;
                                }
                                let written_predicates: u32 = match op {
                                    0x802 | 0x805 | 0x819 | 0x823 | 0x91a | 0x945 | 0x947 => 0,
                                    0x212 | 0x812 | 0x224 | 0x424 | 0x624 | 0x824 | 0xb63 => {
                                        1u32 << definition.bits(81, 3)
                                    }
                                    0x810 | 0x81c => {
                                        (1u32 << definition.bits(81, 3))
                                            | (1u32 << definition.bits(84, 3))
                                    }
                                    _ => u32::MAX,
                                };
                                predicate_clobbered |=
                                    (written_predicates & (1u32 << (native_predicate & 7))) != 0;
                                if op == 0xb63 {
                                    let count = definition.bits(72, 4).count_ones();
                                    let high = definition.bits(64, 8);
                                    let packed = definition.bits(79, 1) != 0;
                                    let first_count = if packed {
                                        if high == 255 { count.div_ceil(2) } else { 1u32 }
                                    } else if high == 255 {
                                        count
                                    } else {
                                        count.min(2)
                                    };
                                    let second_count = if packed {
                                        u32::from(count > 2)
                                    } else {
                                        count.saturating_sub(2)
                                    };
                                    for i in 0..2u32 {
                                        if packed_offsets[i as usize].is_some() {
                                            continue;
                                        }
                                        let reg = source_b + i;
                                        if (target != 255
                                            && reg >= target
                                            && reg < target + first_count)
                                            || (high != 255
                                                && reg >= high
                                                && reg < high + second_count)
                                        {
                                            fail_case!("native per-tap gather offset clobber");
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if !ok {
                                        break;
                                    }
                                    continue;
                                }
                                let mut count = write_count(definition);
                                match op {
                                    0x827 | 0x307 | 0x211 | 0x811 | 0xa11 | 0x624 | 0x831
                                    | 0x832 | 0x224 => count = Some(1),
                                    0x805 => count = Some(2),
                                    0x945 | 0x947 | 0x91a => count = Some(0),
                                    _ => {}
                                }
                                let Some(count) = count else {
                                    fail_case!("native per-tap gather offset proof");
                                    ok = false;
                                    break;
                                };
                                for i in 0..2u32 {
                                    if packed_offsets[i as usize].is_some()
                                        || target == 255
                                        || source_b + i < target
                                        || source_b + i >= target + count
                                    {
                                        continue;
                                    }
                                    let mv = op == 0x802
                                        && definition.bits(24, 8) == 0
                                        && definition.words[2] == 0xf00;
                                    let imad = op == 0x424
                                        && definition.bits(24, 8) == 255
                                        && definition.words[2] == 0x078e_00ff;
                                    let same_guard = imad
                                        && definition.bits(12, 4) == native_predicate
                                        && !predicate_clobbered;
                                    if (!mv && !imad)
                                        || (definition.bits(12, 4) != 7 && !same_guard)
                                        || (definition.words[3] & 0xc000_01ff) != 0
                                    {
                                        fail_case!("native per-tap gather nonconstant offsets");
                                        ok = false;
                                        break;
                                    }
                                    imad_offsets |= imad;
                                    packed_offsets[i as usize] = Some(definition.words[1]);
                                }
                                if !ok {
                                    break;
                                }
                            }
                            if ok && !half && !imad_offsets {
                                let mut terminal = false;
                                for instruction in code {
                                    if instruction.bits(12, 4) == 15 {
                                        continue;
                                    }
                                    let op = instruction.bits(0, 12);
                                    if op == 0x94d && instruction.bits(12, 4) == 7 {
                                        terminal = true;
                                        break;
                                    }
                                    if op != 0x326
                                        && op != 0x802
                                        && op != 0x307
                                        && op != 0x421
                                        && op != 0xa20
                                        && op != 0xb63
                                        && op != 0x221
                                        && op != 0x823
                                        && op != 0x423
                                        && op != 0x223
                                        && op != 0x308
                                        && op != 0x220
                                        && op != 0x820
                                        && op != 0xf55
                                        && op != 0xf56
                                    {
                                        fail_case!("native per-tap gather control-flow proof");
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok && !terminal {
                                    fail_case!("native per-tap gather terminal proof");
                                    ok = false;
                                }
                            }
                            if ok {
                                for packed in &packed_offsets {
                                    let Some(packed_val) = *packed else {
                                        fail_case!("native per-tap gather missing offsets");
                                        ok = false;
                                        break;
                                    };
                                    // Each byte is a signed 6-bit offset; gather reads the low 6 bits.
                                    for shift in (0..32u32).step_by(8) {
                                        let value = (packed_val >> shift) & 255;
                                        if value > 31 && value < 224 {
                                            fail_case!("native per-tap gather offset range");
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if !ok {
                                        break;
                                    }
                                }
                            }
                            if ok {
                                for (i, packed) in packed_offsets.iter().enumerate() {
                                    ctx.emit(
                                        (OP_MOV32I | 0x7_f000)
                                            | u64::from(248 + i as u32)
                                            | (u64::from(packed.unwrap()) << 20),
                                    );
                                }
                            }
                        }
                    }
                    if ok {
                        let predicate = ctx.predicate;
                        let y = if !offsets && !per_tap && !depth {
                            source_b
                        } else if source_a == 255 {
                            255u32
                        } else {
                            source_a + 1
                        };
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | 250
                                | (15u64 << 39)
                                | (u64::from(source_a) << 20),
                        );
                        ctx.emit(
                            0x5c98_0000_0000_0000
                                | predicate
                                | 251
                                | (15u64 << 39)
                                | (u64::from(if array { source_a + 1 } else { y }) << 20),
                        );
                        if array {
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | 252
                                    | (15u64 << 39)
                                    | (u64::from(source_b) << 20),
                            );
                        }
                        let meta_source = if array && depth { source_b + 1 } else { source_b };
                        let off_mode = if per_tap {
                            2u32
                        } else if offsets {
                            1
                        } else {
                            0
                        };
                        if second_buffer {
                            let meta = if per_tap { 247u32 } else { 246 };
                            ctx.emit(
                                0x4c98_0000_0007_0000
                                    | u64::from(meta)
                                    | (15u64 << 39)
                                    | (u64::from(descriptor_offset) << 20)
                                    | (u64::from(binding) << 34),
                            );
                            if offsets || depth {
                                ctx.emit(
                                    0x5c98_0000_0000_0000
                                        | predicate
                                        | 247
                                        | (15u64 << 39)
                                        | (u64::from(meta_source) << 20),
                                );
                            }
                            ctx.emit(
                                0xdec0_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (250u64 << 8)
                                    | (u64::from(meta) << 20)
                                    | (u64::from(if array { 3u32 } else { 2 }) << 28)
                                    | (u64::from(mask) << 31)
                                    | (u64::from(off_mode) << 36)
                                    | (u64::from(ctx.insn.bits(87, 2)) << 38)
                                    | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                    | (u64::from(depth) << 50)
                                    | (7u64 << 51),
                            );
                        } else if bindless {
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | 246
                                    | (15u64 << 39)
                                    | (u64::from(handle) << 20),
                            );
                            if offsets {
                                ctx.emit(
                                    0x5c98_0000_0000_0000
                                        | predicate
                                        | 247
                                        | (15u64 << 39)
                                        | (u64::from(source_b) << 20),
                                );
                            }
                            ctx.emit(
                                0xdec0_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (250u64 << 8)
                                    | (246u64 << 20)
                                    | (u64::from(if array { 3u32 } else { 2 }) << 28)
                                    | (u64::from(mask) << 31)
                                    | (u64::from(offsets) << 36)
                                    | (u64::from(ctx.insn.bits(87, 2)) << 38)
                                    | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                    | (7u64 << 51),
                            );
                        } else {
                            if offsets || depth {
                                ctx.emit(
                                    0x5c98_0000_0000_0000
                                        | predicate
                                        | 246
                                        | (15u64 << 39)
                                        | (u64::from(meta_source) << 20),
                                );
                            }
                            let meta_reg = if per_tap {
                                248u32
                            } else if offsets || depth {
                                246
                            } else {
                                255
                            };
                            ctx.emit(
                                0xc800_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (250u64 << 8)
                                    | (u64::from(meta_reg) << 20)
                                    | (u64::from(if array { 3u32 } else { 2 }) << 28)
                                    | (u64::from(mask) << 31)
                                    | (u64::from(descriptor_offset) << 36)
                                    | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                    | (u64::from(depth) << 50)
                                    | (7u64 << 51)
                                    | (u64::from(off_mode) << 54)
                                    | (u64::from(ctx.insn.bits(87, 2)) << 56),
                            );
                        }
                        if half {
                            // Gather writes its taps packed from R250; an odd last tap pairs with RZ.
                            let taps = mask.count_ones();
                            let mut i = 0u32;
                            while i * 2 < taps {
                                ctx.emit(
                                    0x5ca8_0000_0000_0000
                                        | predicate
                                        | 246
                                        | (1u64 << 8)
                                        | (2u64 << 10)
                                        | (u64::from(250 + i * 2) << 20),
                                );
                                let hi_src = if i * 2 + 1 < taps { 251 + i * 2 } else { 255u32 };
                                ctx.emit(
                                    0x5ca8_0000_0000_0000
                                        | predicate
                                        | 247
                                        | (1u64 << 8)
                                        | (2u64 << 10)
                                        | (u64::from(hi_src) << 20),
                                );
                                ctx.emit(
                                    0x5c18_0000_0000_0000
                                        | predicate
                                        | (if i == 0 { ctx.dest } else { u64::from(second_dest) })
                                        | (247u64 << 8)
                                        | (246u64 << 20)
                                        | (16u64 << 39),
                                );
                                i += 1;
                            }
                        } else {
                            let components = mask.count_ones();
                            let split = second_dest != 255;
                            for i in 0..components {
                                let target = if !split || i < 2 {
                                    if dest_u32 == 255 { 255 } else { dest_u32 + i }
                                } else {
                                    second_dest + (i - 2)
                                };
                                if target != 255 {
                                    ctx.emit(
                                        0x5c98_0000_0000_0000
                                            | predicate
                                            | u64::from(target)
                                            | (15u64 << 39)
                                            | (u64::from(250 + i) << 20),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            0xb60 | 0xf60 | 0x361 => {
                // TEX; 0xf60: handle in a uniform register; 0x361: TEX.B.
                let bindless = opcode != 0xb60;
                let handle = if opcode == 0xf60 {
                    ctx.uniform_register(ctx.insn.bits(40, 6))
                } else {
                    255u32
                };
                if bindless
                    && ((opcode == 0xf60
                        && (handle == u32::MAX || handle >= 246 || ctx.insn.bits(46, 13) != 0))
                        || (opcode == 0x361
                            && (ctx.insn.bits(40, 19) != 0 || ctx.insn.bits(87, 3) > 3)))
                {
                    fail_case!("native bindless texture mode");
                } else {
                    let mask = ctx.insn.bits(72, 4);
                    let second_dest = ctx.insn.bits(64, 8);
                    const RG_MASKS: [u32; 8] = [1, 2, 4, 8, 3, 9, 10, 12];
                    const RGBA_MASKS: [u32; 5] = [7, 11, 13, 14, 15];
                    let split = second_dest != 255;
                    let depth_compare = ctx.insn.bits(78, 1) != 0;
                    let dimension = ctx.insn.bits(61, 3);
                    let lod = ctx.insn.bits(87, 3);
                    let source_a = ctx.insn.bits(24, 8);
                    let source_b = ctx.insn.bits(32, 8);
                    let dest_u32 = ctx.dest as u32;
                    let predicate = ctx.predicate;
                    if !bindless
                        && dimension == 5
                        && depth_compare
                        && lod == 0
                        && !split
                        && mask == 1
                        && ctx.insn.bits(77, 1) == 0
                        && (ctx.result.required_texture_buffer == u32::MAX
                            || ctx.result.required_texture_buffer == ctx.bank())
                    {
                        if ctx.insn.bits(60, 1) == 0
                            || ctx.insn.bits(76, 2) != 0
                            || ctx.insn.bits(81, 3) != 7
                            || ctx.insn.bits(59, 1) != 0
                            || !ctx.tex_word_in_range()
                            || ctx.bank() >= 18
                            || (source_a & 1) != 0
                            || (source_b & 1) != 0
                            || source_a >= 248
                            || source_b >= 248
                            || dest_u32 >= 248
                        {
                            fail_case!("native array depth comparison sample mode");
                        } else {
                            let bank = ctx.bank();
                            if !ctx.bind_texture_buffer(bank) {
                                fail_case!("native texture descriptor buffer conflict");
                            } else {
                                for i in 0..3u32 {
                                    let source = if i < 2 { source_a + i } else { source_b };
                                    ctx.emit(
                                        0x5c98_0000_0000_0000
                                            | predicate
                                            | u64::from(250 + i)
                                            | (15u64 << 39)
                                            | (u64::from(source) << 20),
                                    );
                                }
                                let tex_off = ctx.tex_word_offset();
                                ctx.emit(
                                    0xc000_0000_0000_0000
                                        | predicate
                                        | ctx.dest
                                        | (250u64 << 8)
                                        | (u64::from(source_b + 1) << 20)
                                        | (3u64 << 28)
                                        | (1u64 << 31)
                                        | (u64::from(tex_off) << 36)
                                        | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                        | (1u64 << 50)
                                        | (7u64 << 51),
                                );
                            }
                        }
                    } else {
                        let mut swizzle = u32::MAX;
                        if split {
                            for (i, &m) in RGBA_MASKS.iter().enumerate() {
                                if m == mask {
                                    swizzle = i as u32;
                                }
                            }
                        } else {
                            for (i, &m) in RG_MASKS.iter().enumerate() {
                                if m == mask {
                                    swizzle = i as u32;
                                }
                            }
                        }
                        let use_general = bindless
                            || ctx.insn.bits(60, 1) == 0
                            || (dimension != 1 && dimension != 5)
                            || swizzle == u32::MAX
                            || ctx.insn.bits(76, 2) != 0
                            || ctx.insn.bits(81, 3) != 7
                            || (lod > 1 && (lod != 3 || dimension != 1 || depth_compare))
                            || (lod == 3 && ((source_a & 1) != 0 || source_a >= 249))
                            || ctx.insn.bits(59, 1) != 0
                            || ctx.insn.bits(40, 14) > 0x1fff
                            || ctx.insn.bits(54, 5) != 2
                            || dest_u32 == 255
                            || ((mask & (mask - 1)) != 0
                                && ((dest_u32 & 1) != 0 || dest_u32 >= 254))
                            || (split
                                && mask == 15
                                && ((second_dest & 1) != 0 || second_dest >= 254))
                            || (depth_compare
                                && (dimension != 1
                                    || split
                                    || mask != 1
                                    || (source_a & 1) != 0
                                    || source_a >= 249))
                            || (dimension == 5 && ((source_a & 1) != 0 || source_a >= 249))
                            || !ctx.bind_texture_buffer(2);
                        if use_general {
                            // General form: gather native operand list into Maxwell TEX's
                            // coordinate and meta registers, sample into scratch, and copy out.
                            const COORDINATE_COUNT: [u32; 8] = [1, 2, 3, 3, 2, 3, 0, 4];
                            const MAXWELL_TYPE: [u32; 8] = [0, 2, 4, 6, 1, 3, 0, 7];
                            let offsets = ctx.insn.bits(76, 1) != 0;
                            let ndv = ctx.insn.bits(77, 1);
                            let general_ok = if dimension == 6
                                || ctx.insn.bits(81, 3) != 7
                                || ctx.insn.bits(59, 1) != u32::from(opcode == 0x361)
                                || (!bindless && (!ctx.tex_word_in_range() || ctx.bank() >= 18))
                                || (lod > 3 && lod != 6 && lod != 7)
                                || (depth_compare && mask != 1)
                                || mask == 0
                            {
                                false
                            } else {
                                let coordinates = COORDINATE_COUNT[dimension as usize];
                                let has_lod = lod == 2 || lod == 3 || lod == 6 || lod == 7;
                                let handle_slot = u32::from(opcode == 0x361);
                                let count = coordinates
                                    + handle_slot
                                    + u32::from(has_lod)
                                    + u32::from(offsets)
                                    + u32::from(depth_compare);
                                let in_a = if opcode == 0x361 && ctx.insn.bits(60, 1) == 0 {
                                    coordinates
                                } else if count <= 4 {
                                    count.div_ceil(2)
                                } else {
                                    coordinates
                                };
                                let value = |i: u32| -> u32 {
                                    if i < in_a {
                                        if source_a == 255 { 255 } else { source_a + i }
                                    } else if source_b == 255 {
                                        255
                                    } else {
                                        source_b + (i - in_a)
                                    }
                                };
                                let limit =
                                    if uses_uniform_bank { high_uniform_base } else { 246u32 };
                                let texture_handle =
                                    if opcode == 0x361 { value(coordinates) } else { handle };
                                if (source_a != 255 && source_a + in_a > limit)
                                    || (count > in_a
                                        && source_b != 255
                                        && source_b + (count - in_a) > limit)
                                    || (bindless && texture_handle >= 246)
                                {
                                    false
                                } else {
                                    let binding = ctx.bank();
                                    let descriptor_offset = ctx.tex_word_offset();
                                    let second_buffer =
                                        !bindless && !ctx.bind_texture_buffer(binding);
                                    let tex_b = bindless || second_buffer;
                                    let copy =
                                        |ctx: &mut LoweringCtx<'_>, target: u32, source: u32| {
                                            ctx.emit(
                                                0x5c98_0000_0000_0000
                                                    | predicate
                                                    | u64::from(target)
                                                    | (15u64 << 39)
                                                    | (u64::from(source) << 20),
                                            );
                                        };
                                    for i in 0..coordinates {
                                        copy(&mut ctx, 250 + i, value(i));
                                    }
                                    let mut meta = 246u32;
                                    let mut next = coordinates + handle_slot;
                                    if bindless {
                                        copy(&mut ctx, meta, texture_handle);
                                        meta += 1;
                                    } else if second_buffer {
                                        ctx.emit(
                                            0x4c98_0000_0007_0000
                                                | u64::from(meta)
                                                | (15u64 << 39)
                                                | (u64::from(descriptor_offset) << 20)
                                                | (u64::from(binding) << 34),
                                        );
                                        meta += 1;
                                    }
                                    if has_lod {
                                        copy(&mut ctx, meta, value(next));
                                        meta += 1;
                                        next += 1;
                                    }
                                    if offsets {
                                        copy(&mut ctx, meta, value(next));
                                        meta += 1;
                                        next += 1;
                                    }
                                    if depth_compare {
                                        copy(&mut ctx, meta, value(next));
                                        meta += 1;
                                    }
                                    if tex_b {
                                        ctx.emit(
                                            0xde80_0000_0000_0000
                                                | predicate
                                                | 250
                                                | (250u64 << 8)
                                                | (246u64 << 20)
                                                | (u64::from(MAXWELL_TYPE[dimension as usize])
                                                    << 28)
                                                | (u64::from(mask) << 31)
                                                | (u64::from(ndv) << 35)
                                                | (u64::from(offsets) << 36)
                                                | (u64::from(lod) << 37)
                                                | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                                | (u64::from(depth_compare) << 50)
                                                | (7u64 << 51),
                                        );
                                    } else {
                                        ctx.emit(
                                            0xc000_0000_0000_0000
                                                | predicate
                                                | 250
                                                | (250u64 << 8)
                                                | (u64::from(if meta == 246 {
                                                    255u32
                                                } else {
                                                    246
                                                }) << 20)
                                                | (u64::from(MAXWELL_TYPE[dimension as usize])
                                                    << 28)
                                                | (u64::from(mask) << 31)
                                                | (u64::from(ndv) << 35)
                                                | (u64::from(descriptor_offset) << 36)
                                                | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                                | (u64::from(depth_compare) << 50)
                                                | (7u64 << 51)
                                                | (u64::from(offsets) << 54)
                                                | (u64::from(lod) << 55),
                                        );
                                    }
                                    let components = mask.count_ones();
                                    if ctx.insn.bits(79, 1) != 0 {
                                        let pack = |ctx: &mut LoweringCtx<'_>,
                                                    target: u32,
                                                    low: u32,
                                                    high: u32| {
                                            if target == 255 {
                                                return;
                                            }
                                            ctx.emit(
                                                0x5ca8_0000_0000_0000
                                                    | predicate
                                                    | 246
                                                    | (1u64 << 8)
                                                    | (2u64 << 10)
                                                    | (u64::from(low) << 20),
                                            );
                                            ctx.emit(
                                                0x5ca8_0000_0000_0000
                                                    | predicate
                                                    | 247
                                                    | (1u64 << 8)
                                                    | (2u64 << 10)
                                                    | (u64::from(high) << 20),
                                            );
                                            ctx.emit(
                                                0x5c18_0000_0000_0000
                                                    | predicate
                                                    | u64::from(target)
                                                    | (247u64 << 8)
                                                    | (246u64 << 20)
                                                    | (16u64 << 39),
                                            );
                                        };
                                        pack(
                                            &mut ctx,
                                            dest_u32,
                                            250,
                                            if components > 1 { 251 } else { 255 },
                                        );
                                        if components > 2 {
                                            let second_target = if split {
                                                second_dest
                                            } else if dest_u32 == 255 {
                                                255
                                            } else {
                                                dest_u32 + 1
                                            };
                                            pack(
                                                &mut ctx,
                                                second_target,
                                                252,
                                                if components > 3 { 253 } else { 255 },
                                            );
                                        }
                                    } else {
                                        for i in 0..components {
                                            let target = if !split || i < 2 {
                                                if dest_u32 == 255 { 255 } else { dest_u32 + i }
                                            } else {
                                                second_dest + (i - 2)
                                            };
                                            if target != 255 {
                                                copy(&mut ctx, target, 250 + i);
                                            }
                                        }
                                    }
                                    true
                                }
                            };
                            if !general_ok {
                                fail_case!("native texture mode or descriptor binding");
                            }
                        } else {
                            let mode_bits = if dimension == 5 {
                                if lod != 0 { 8u32 } else { 7 }
                            } else if depth_compare {
                                if lod != 0 { 6 } else { 4 }
                            } else if lod == 3 {
                                3
                            } else if lod != 0 {
                                2
                            } else {
                                1
                            };
                            ctx.emit(
                                (0xd800_0000_0000_0000 & !(u64::from(ctx.insn.bits(79, 1)) << 59))
                                    | predicate
                                    | ctx.dest
                                    | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                    | (u64::from(ctx.insn.bits(32, 8)) << 20)
                                    | (u64::from(ctx.insn.bits(64, 8)) << 28)
                                    | (u64::from(ctx.insn.bits(40, 14)) << 36)
                                    | (u64::from(ctx.insn.bits(90, 1)) << 49)
                                    | (u64::from(swizzle) << 50)
                                    | (u64::from(mode_bits) << 53),
                            );
                        }
                    }
                }
            }
            0x816 => {
                // Captured PRMT half-word concatenation and general byte permutation.
                if ctx.insn.words[1] > 0xffff || (ctx.insn.words[2] & !0xffu32) != 0 {
                    fail_case!("native permutation mode");
                } else if ctx.insn.words[1] != 0x5410
                    && ctx.insn.words[1] != 0x5432
                    && ctx.insn.words[1] != 0x7610
                    && ctx.insn.words[1] != 0x7632
                {
                    let a = ctx.insn.bits(24, 8);
                    let c = ctx.insn.bits(64, 8);
                    if a >= 250 && a != 255 {
                        fail_case!("native permutation source");
                    } else {
                        let predicate = ctx.predicate;
                        ctx.mov_imm(250, 0);
                        for i in 0..4u32 {
                            let select = (ctx.insn.words[1] >> (i * 4)) & 0xf;
                            let source = if (select & 4) != 0 { c } else { a };
                            let position = (select & 3) * 8;
                            let bfe_ctrl = if (select & 8) != 0 {
                                (position + 7) | (1u32 << 8)
                            } else {
                                position | (8u32 << 8)
                            };
                            ctx.emit(
                                0x3800_0000_0000_0000
                                    | predicate
                                    | 251
                                    | (u64::from(source) << 8)
                                    | (u64::from(bfe_ctrl) << 20)
                                    | (u64::from((select >> 3) & 1) << 48),
                            );
                            ctx.emit(
                                0x36f0_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (251u64 << 8)
                                    | (u64::from((i * 8) | (8u32 << 8)) << 20)
                                    | (250u64 << 39),
                            );
                        }
                        let w = ctx.base(0x5c10_0000_0000_0000) | (250u64 << 8) | (255u64 << 20);
                        ctx.emit(w);
                    }
                } else {
                    let a = ctx.insn.bits(24, 8);
                    let b = ctx.insn.bits(64, 8);
                    let predicate = ctx.predicate;
                    if ctx.insn.words[1] != 0x5432 && ctx.insn.words[1] != 0x7632 {
                        ctx.emit(
                            OP_LOP32I | predicate | 250 | (u64::from(a) << 8) | (0xffffu64 << 20),
                        );
                    } else {
                        ctx.emit(
                            0x3828_0000_0000_0000
                                | predicate
                                | 250
                                | (u64::from(a) << 8)
                                | (16u64 << 20),
                        );
                    }
                    if ctx.insn.words[1] == 0x7610 || ctx.insn.words[1] == 0x7632 {
                        ctx.emit(
                            OP_LOP32I
                                | predicate
                                | 251
                                | (u64::from(b) << 8)
                                | (0xffff_0000u64 << 20),
                        );
                        let w = ctx.base(0x5c10_0000_0000_0000) | (250u64 << 8) | (251u64 << 20);
                        ctx.emit(w);
                    } else {
                        let w = ctx.base(0x5c18_0000_0000_0000)
                            | (u64::from(b) << 8)
                            | (250u64 << 20)
                            | (16u64 << 39);
                        ctx.emit(w);
                    }
                }
            }
            0x307 | 0xb07 => {
                // FRND.F32 / FRND.F16, round to an integral floating-point value (0xb07: cbuf).
                if opcode == 0x307 && (ctx.insn.words[2] & !0xc000u32) == 0x0010_0800 {
                    if ctx.insn.bits(24, 8) != 0
                        || (ctx.insn.words[1] & !0x1000_00ffu32) != 0
                        || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    {
                        fail_case!("native half round mode");
                    } else {
                        let w = ctx.base(0x5ca8_0000_0000_0000)
                            | (1u64 << 8)
                            | (1u64 << 10)
                            | (u64::from(ctx.insn.bits(32, 8)) << 20)
                            | (u64::from(8 + ctx.insn.bits(78, 2)) << 39)
                            | (u64::from(ctx.insn.bits(60, 1)) << 41);
                        ctx.emit(w);
                    }
                } else if ctx.insn.bits(75, 2) != 2
                    || ctx.insn.bits(84, 2) != 2
                    || ctx.insn.bits(81, 3) != 0
                    || ctx.insn.bits(86, 6) != 0
                {
                    fail_case!("native floating round format");
                } else if opcode == 0xb07 && !ctx.valid_cbuf() {
                    fail_case!("native constant buffer address");
                } else {
                    let w = ctx.base(if opcode == 0xb07 {
                        0x4ca8_0000_0000_0000
                    } else {
                        0x5ca8_0000_0000_0000
                    }) | (2u64 << 8)
                        | (2u64 << 10)
                        | (if opcode == 0xb07 {
                            ctx.cbuf()
                        } else {
                            u64::from(ctx.insn.bits(32, 8)) << 20
                        })
                        | (u64::from(8 + ctx.insn.bits(78, 2)) << 39)
                        | (u64::from(ctx.insn.bits(80, 1)) << 44)
                        | (u64::from(ctx.insn.bits(63, 1)) << 45)
                        | (u64::from(ctx.insn.bits(62, 1)) << 49);
                    ctx.emit(w);
                }
            }
            0x324 | 0x924 => {
                if !geometry_stage {
                    fail_case!("native geometry output outside geometry stage");
                } else {
                    let kind = ctx.insn.bits(78, 2);
                    if (ctx.insn.words[2] & !0xc000u32) != 0 {
                        fail_case!("native geometry output mode");
                    } else if kind == 0
                        && (opcode != 0x324 || ctx.dest != 255 || ctx.insn.words[1] != 255)
                    {
                        fail_case!("native geometry finalization mode");
                    } else {
                        let handle = u64::from(ctx.insn.bits(24, 8)) << 8;
                        let flags = u64::from(kind) << 39;
                        if opcode == 0x324 {
                            if (ctx.insn.words[1] & !0xffu32) != 0 {
                                fail_case!("native geometry output stream");
                            } else {
                                let w = ctx.base(0xfbe0_0000_0000_0000)
                                    | handle
                                    | (u64::from(ctx.insn.words[1]) << 20)
                                    | flags;
                                ctx.emit(w);
                            }
                        } else if ctx.insn.words[1] > 0x7_ffff {
                            fail_case!("native geometry output stream");
                        } else {
                            let w = ctx.base(0xf6e0_0000_0000_0000)
                                | handle
                                | (u64::from(ctx.insn.words[1]) << 20)
                                | flags;
                            ctx.emit(w);
                        }
                    }
                }
            }
            0x920 => {
                // AL2P Rd, Ra, offset: physical address of attribute offset indexed by Ra.
                if ctx.insn.bits(32, 8) != 0 || ctx.insn.bits(51, 13) != 0 || ctx.insn.words[2] != 0
                {
                    fail_case!("native attribute to physical mode");
                } else {
                    let w = ctx.base(0xefa0_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.bits(40, 11)) << 20);
                    ctx.emit(w);
                }
            }
            0x321 | 0x322 => {
                // ALD / AST.
                let patch = ctx.insn.bits(76, 1) != 0;
                let physical = ctx.insn.bits(77, 1) != 0;
                let output = ctx.insn.bits(79, 1) != 0;
                let address = ctx.insn.bits(40, 10);
                let indexing = ctx.insn.bits(24, 8);
                let components = ctx.insn.bits(74, 2) + 1;
                let tessellation_coordinates = tessellation_stage == TessellationStage::Evaluation
                    && opcode == 0x321
                    && !patch
                    && address >= 0x2f0
                    && address + components * 4 <= 0x2f8;
                if (physical
                    && (patch
                        || address != 0
                        || indexing == 255
                        || tessellation_stage != TessellationStage::None))
                    || (patch && tessellation_stage == TessellationStage::None)
                    || (output && ((!patch && !tessellation_coordinates) || opcode != 0x321))
                    || (patch
                        && opcode == 0x321
                        && output != (tessellation_stage == TessellationStage::Control))
                    || (patch
                        && opcode == 0x322
                        && tessellation_stage != TessellationStage::Control)
                {
                    fail_case!("native indexed/patch attribute access");
                } else if !address.is_multiple_of(4)
                    || address + components * 4 > 0x400
                    || (!physical && indexing != 255)
                {
                    fail_case!("native attribute address or indexing");
                } else if opcode == 0x322 && address == 0x5c && components == 1 {
                    // a[0x5c] has no Maxwell meaning (per-primitive hint such as shading rate).
                } else {
                    let mut value_reg =
                        if opcode == 0x321 { ctx.dest as u32 } else { ctx.insn.bits(32, 8) };
                    let mut emit_attr = true;
                    if value_reg == 255 {
                        if opcode == 0x321 {
                            emit_attr = false;
                        } else {
                            for i in 0..components {
                                ctx.mov_imm(250 + i, 0);
                            }
                            value_reg = 250;
                        }
                    }
                    if emit_attr {
                        if value_reg + components > 255 {
                            fail_case!("native attribute register range");
                        } else {
                            let vertex = if opcode == 0x321 {
                                ctx.insn.bits(32, 8)
                            } else {
                                ctx.insn.bits(64, 8)
                            };
                            let translated = (if opcode == 0x321 {
                                0xefd8_0000_0000_0000u64
                            } else {
                                0xeff0_0000_0000_0000u64
                            }) | ctx.predicate
                                | u64::from(value_reg)
                                | (u64::from(if physical { indexing } else { 255 }) << 8)
                                | (u64::from(address) << 20)
                                | (u64::from(patch) << 31)
                                | (u64::from(output) << 32)
                                | (u64::from(vertex) << 39)
                                | (u64::from(components - 1) << 47);
                            ctx.emit(translated);
                        }
                    }
                }
            }
            0x387 | 0x983 | 0x987 => {
                // LDL / STL: size in bits 73-75 (U8/S8/U16/S16/32/64/128), load bit 85 (.LU) hint.
                let store = opcode != 0x983;
                let size = ctx.insn.bits(73, 3);
                let uniform_address = ctx.insn.bits(91, 1) != 0;
                let data = ctx.insn.bits(32, 8);
                let offset = ctx.insn.bits(40, 24);
                let mut address = ctx.insn.bits(24, 8);
                let words = if size == 6 {
                    4u32
                } else if size == 5 {
                    2
                } else {
                    1
                };
                let value = if store { data } else { ctx.dest as u32 };
                let bytes = if size < 2 {
                    1u32
                } else if size < 4 {
                    2
                } else {
                    4
                };
                let register_limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                let value_limit = if uses_uniform_bank { high_uniform_base } else { 248u32 };
                let allowed = (if store { 0xe00u32 } else { 0x20_0e00 })
                    | if uniform_address { 0x0800_0000 | if store { 0x3f } else { 0 } } else { 0 };
                if (address != 255 && address >= register_limit)
                    || (store && ctx.insn.bits(16, 8) != 0)
                    || (!store && data != 0 && !uniform_address)
                    || (value != 255 && (value + words > value_limit || (value & (words - 1)) != 0))
                    || (!store && value == 255)
                    || (opcode == 0x987 && !uniform_address)
                    || (offset & (bytes - 1)) != 0
                    || offset + bytes * words > 0x80_0000
                    || size > 6
                    || (ctx.insn.words[2] & !allowed) != 0x0010_0000
                {
                    fail_case!("native local scalar spill mode");
                } else {
                    let predicate = ctx.predicate;
                    let mut ok = true;
                    if uniform_address {
                        let uniform =
                            ctx.uniform_register(if store { ctx.insn.bits(64, 6) } else { data });
                        if uniform == u32::MAX {
                            fail_case!("native local spill uniform address");
                            ok = false;
                        } else if address == 255 {
                            address = uniform;
                        } else if uniform != 255 {
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 252
                                    | (u64::from(uniform) << 8)
                                    | (u64::from(address) << 20),
                            );
                            address = 252;
                        }
                    }
                    if ok {
                        if !store && words > 1 && address >= value && address < value + words {
                            ctx.emit(
                                0x5c98_0000_0000_0000
                                    | predicate
                                    | 252
                                    | (15u64 << 39)
                                    | (u64::from(address) << 20),
                            );
                            address = 252;
                        }
                        for word in 0..words {
                            ctx.emit(
                                (if store {
                                    0xef50_0000_0000_0000u64
                                } else {
                                    0xef40_0000_0000_0000u64
                                }) | predicate
                                    | u64::from(if value == 255 { 255 } else { value + word })
                                    | (u64::from(address) << 8)
                                    | (u64::from(offset + 4 * word) << 20)
                                    | (u64::from(if size < 4 { size } else { 4 }) << 48),
                            );
                        }
                    }
                }
            }
            0x803 => {
                // P2R PR, register merge source, immediate mask, byte select (76-77).
                if ctx.insn.words[1] > 0x7f || (ctx.insn.words[2] & !0x3000u32) != 0 {
                    fail_case!("native predicate-to-register mode");
                } else {
                    let w = ctx.base(0x38e8_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.words[1]) << 20)
                        | (u64::from(ctx.insn.bits(76, 2)) << 41);
                    ctx.emit(w);
                }
            }
            0x804 => {
                // R2P PR, register, immediate mask, byte select (76-77).
                if ctx.insn.bits(16, 8) != 0
                    || ctx.insn.words[1] > 0x7f
                    || (ctx.insn.words[2] & !0x3000u32) != 0
                {
                    fail_case!("native register-to-predicate mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x38f0_0000_0000_0000
                            | predicate
                            | (u64::from(ctx.insn.bits(24, 8)) << 8)
                            | (u64::from(ctx.insn.words[1]) << 20)
                            | (u64::from(ctx.insn.bits(76, 2)) << 41),
                    );
                }
            }
            0xc02 | 0x202 | 0x802 | 0xa02 => {
                // MOV uniform / register / immediate / constant buffer.
                // Bits 72-75 are the quad-lane write mask.
                let lane_mask = ctx.insn.bits(72, 4);
                if opcode == 0x202
                    && lane_mask.count_ones() == 1
                    && ctx.insn.bits(76, 16) == 0
                    && ctx.insn.bits(40, 24) == 0
                {
                    let guest = (ctx.predicate >> 16) & 15;
                    ctx.save_predicate(1u32 << 6);
                    ctx.emit(0xf0c8_0000_0007_0000 | 250); // S2R R250, SR_LANEID
                    ctx.emit((OP_LOP32I | 0x7_0000) | 250 | (250u64 << 8) | (3u64 << 20));
                    ctx.emit(
                        (OP_MOV32I | 0x7_0000)
                            | 251
                            | (15u64 << 12)
                            | (u64::from(lane_mask.trailing_zeros()) << 20),
                    );
                    ctx.emit(
                        0x5b60_0000_0007_0000
                            | 7
                            | (6u64 << 3)
                            | (250u64 << 8)
                            | (251u64 << 20)
                            | ((guest & 7) << 39)
                            | ((guest >> 3) << 42)
                            | (2u64 << 49),
                    );
                    ctx.emit(
                        0x5c98_0000_0000_0000
                            | (6u64 << 16)
                            | ctx.dest
                            | (15u64 << 39)
                            | (u64::from(ctx.insn.bits(32, 8)) << 20),
                    );
                    ctx.restore_predicate(1u32 << 6);
                } else if lane_mask != 15
                    || (ctx.insn.bits(76, 16)
                        & !if opcode == 0xc02 || opcode == 0xa02 { 0x8000u32 } else { 0 })
                        != 0
                {
                    fail_case!("native MOV modifiers");
                } else if opcode == 0x802 {
                    let w =
                        ctx.base(OP_MOV32I) | (15u64 << 12) | (u64::from(ctx.insn.words[1]) << 20);
                    ctx.emit(w);
                } else if opcode == 0xc02 {
                    let source = if ctx.insn.words[1] < 64 {
                        ctx.uniform_register(ctx.insn.words[1])
                    } else {
                        u32::MAX
                    };
                    if source == u32::MAX || ctx.insn.words[2] != 0x0800_0f00 {
                        fail_case!("native uniform move source");
                    } else {
                        let w = ctx.base(0x5c98_0000_0000_0000)
                            | (15u64 << 39)
                            | (u64::from(source) << 20);
                        ctx.emit(w);
                    }
                } else if opcode == 0x202 {
                    if ctx.insn.bits(40, 24) != 0 {
                        fail_case!("native MOV register modifiers");
                    } else {
                        let w = ctx.base(0x5c98_0000_0000_0000)
                            | (15u64 << 39)
                            | (u64::from(ctx.insn.bits(32, 8)) << 20);
                        ctx.emit(w);
                    }
                } else if ctx.insn.bits(91, 1) != 0 {
                    if ctx.insn.bits(62, 2) != 0 {
                        fail_case!("native MOV constant buffer");
                    } else {
                        let ur_index = ctx.insn.bits(32, 6);
                        let byte_offset = ctx.insn.bits(38, 16);
                        let target = ctx.dest as u32;
                        if ctx.dest != 255
                            && !ctx.emit_bindless_cbuf(ur_index, byte_offset, target, 4)
                        {
                            fail_case!("native bindless constant buffer address");
                        }
                    }
                } else if !ctx.valid_cbuf() || ctx.insn.bits(62, 2) != 0 {
                    fail_case!("native MOV constant buffer");
                } else {
                    let w = ctx.base(0x4c98_0000_0000_0000) | (15u64 << 39) | ctx.cbuf();
                    ctx.emit(w);
                }
            }
            0x223 | 0x423 | 0x623 | 0x823 | 0xa23 | 0xc23 | 0xe23 => {
                // FFMA.
                let allow_u =
                    opcode == 0x623 || opcode == 0xa23 || opcode == 0xc23 || opcode == 0xe23;
                if ctx.insn.bits(76, 1) != 0
                    || (ctx.insn.bits(81, 11) & !if allow_u { 0x400u32 } else { 0 }) != 0
                {
                    fail_case!("native FFMA denormal/source mode");
                } else {
                    let a = ctx.operand(0, true);
                    let b = ctx.operand(1, true);
                    let c = ctx.operand(2, true);
                    let w = ctx.base(0x5980_0000_0000_0000)
                        | (u64::from(a) << 8)
                        | (u64::from(b) << 20)
                        | (u64::from(c) << 39)
                        | (u64::from(ctx.insn.bits(77, 1)) << 50)
                        | (u64::from(ctx.insn.bits(78, 2)) << 51)
                        | (u64::from(ctx.insn.bits(80, 1)) << 53);
                    ctx.emit(w);
                }
            }
            0x220 | 0x820 | 0xa20 | 0xc20 => {
                // FMUL.
                let scale = ctx.insn.bits(84, 3);
                if ctx.insn.bits(76, 1) != 0
                    || scale == 0
                    || ctx.insn.bits(81, 3) != 0
                    || ctx.insn.bits(87, 4) != 0
                    || (if opcode == 0xc20 {
                        ctx.insn.bits(91, 1) == 0
                    } else {
                        opcode != 0xa20 && ctx.insn.bits(91, 1) != 0
                    })
                    || (scale != 4 && (ctx.insn.bits(80, 1) == 0 || ctx.insn.bits(78, 2) != 0))
                {
                    fail_case!("native FMUL scale/mode");
                } else {
                    let a = ctx.operand(0, true);
                    let b = ctx.operand(1, true);
                    const SCALE_MAP: [u32; 8] = [0, 3, 2, 1, 0, 6, 5, 4];
                    let w = ctx.base(0x5c68_0000_0000_0000)
                        | (u64::from(a) << 8)
                        | (u64::from(b) << 20)
                        | (u64::from(ctx.insn.bits(78, 2)) << 39)
                        | (u64::from(SCALE_MAP[scale as usize]) << 41)
                        | (u64::from(ctx.insn.bits(80, 1)) << 44)
                        | (u64::from(ctx.insn.bits(77, 1)) << 50);
                    ctx.emit(w);
                }
            }
            0x221 | 0x421 | 0x621 | 0x821 | 0xa21 | 0xe21 => {
                // FADD.
                if ctx.insn.bits(81, 10) != 0
                    || (if opcode == 0xe21 {
                        ctx.insn.bits(91, 1) == 0
                    } else {
                        opcode != 0x621 && opcode != 0xa21 && ctx.insn.bits(91, 1) != 0
                    })
                {
                    fail_case!("native FADD mode");
                } else {
                    let form = ctx.insn.bits(9, 3);
                    let a = ctx.operand(0, true);
                    let b =
                        ctx.operand(if form == 2 || form == 3 || form == 7 { 2 } else { 1 }, true);
                    let w = ctx.base(0x5c58_0000_0000_0000)
                        | (u64::from(a) << 8)
                        | (u64::from(b) << 20)
                        | (u64::from(ctx.insn.bits(78, 2)) << 39)
                        | (u64::from(ctx.insn.bits(80, 1)) << 44)
                        | (u64::from(ctx.insn.bits(77, 1)) << 50);
                    ctx.emit(w);
                }
            }
            0x209 | 0x809 | 0xa09 | 0xc09 => {
                // FMNMX, including a uniform source.
                if ctx.insn.bits(74, 6) != 0
                    || ctx.insn.bits(82, 5) != 0
                    || (opcode != 0xc09 && opcode != 0xa09 && ctx.insn.bits(91, 1) != 0)
                {
                    fail_case!("native floating min/max mode");
                } else {
                    let a = ctx.operand(0, true);
                    let b = ctx.operand(1, true);
                    let predicate = ctx.predicate;
                    // .NAN (bit 81): an unordered pair gives canonical NaN.
                    let propagate_nan = ctx.insn.bits(81, 1) != 0;
                    if propagate_nan {
                        ctx.emit(
                            0x5800_0000_0000_0000
                                | predicate
                                | 252
                                | (u64::from(a) << 8)
                                | (u64::from(b) << 20)
                                | (7u64 << 39)
                                | (7u64 << 48),
                        );
                    }
                    let w = ctx.base(0x5c60_0000_0000_0000)
                        | (u64::from(a) << 8)
                        | (u64::from(b) << 20)
                        | (u64::from(ctx.insn.bits(87, 3)) << 39)
                        | (u64::from(ctx.insn.bits(90, 1)) << 42)
                        | (u64::from(ctx.insn.bits(80, 1)) << 44);
                    ctx.emit(w);
                    if propagate_nan {
                        let w0 = ctx.base(0x5c40_0000_0000_0000)
                            | (ctx.dest << 8)
                            | (252u64 << 20)
                            | (7u64 << 48);
                        ctx.emit(w0);
                        ctx.emit(
                            OP_LOP32I
                                | predicate
                                | 252
                                | (252u64 << 8)
                                | (0xffff_ffffu64 << 20)
                                | (2u64 << 53),
                        );
                        ctx.emit(
                            OP_LOP32I | predicate | 252 | (252u64 << 8) | (0x7fff_ffffu64 << 20),
                        );
                        let w1 = ctx.base(0x5c40_0000_0000_0000)
                            | (ctx.dest << 8)
                            | (252u64 << 20)
                            | (1u64 << 41)
                            | (7u64 << 48);
                        ctx.emit(w1);
                    }
                }
            }
            0x308 | 0x908 | 0xb08 | 0xd08 => {
                let operation = ctx.insn.bits(74, 6);
                if opcode == 0x908
                    && (ctx.insn.bits(24, 8) != 0 || (ctx.insn.words[2] & !0xfc00u32) != 0)
                {
                    fail_case!("native immediate MUFU mode");
                } else if operation > 9
                    || operation == 6
                    || operation == 7
                    || (operation == 9 && ctx.insn.bits(73, 1) != 0)
                    || ctx.insn.bits(80, 12) != if opcode == 0xd08 { 0x800 } else { 0 }
                {
                    fail_case!("native MUFU mode");
                } else {
                    // SM70+ MUFU.COS/SIN take the angle in turns; Maxwell MUFU takes radians,
                    // so scale by 2*pi.
                    let turns = operation == 0 || operation == 1;
                    let predicate = ctx.predicate;
                    if ctx.insn.bits(73, 1) != 0 {
                        if opcode != 0x308 || ctx.insn.bits(60, 2) > 1 {
                            fail_case!("native half special-function source");
                        } else {
                            ctx.emit(
                                0x5ca8_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (2u64 << 8)
                                    | (1u64 << 10)
                                    | (u64::from(ctx.insn.bits(32, 8)) << 20)
                                    | (u64::from(ctx.insn.bits(60, 1)) << 41)
                                    | (u64::from(ctx.insn.bits(63, 1)) << 45)
                                    | (u64::from(ctx.insn.bits(62, 1)) << 49),
                            );
                            if turns {
                                ctx.emit(
                                    0x1e00_0000_0000_0000
                                        | predicate
                                        | 250
                                        | (250u64 << 8)
                                        | (0x40c9_0fdbu64 << 20),
                                );
                            }
                            ctx.emit(
                                0x5080_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (250u64 << 8)
                                    | (u64::from(operation) << 20),
                            );
                            let w = ctx.base(0x5ca8_0000_0000_0000)
                                | (1u64 << 8)
                                | (2u64 << 10)
                                | (250u64 << 20);
                            ctx.emit(w);
                        }
                    } else {
                        let mut src = if opcode == 0xd08 {
                            ctx.uniform_register(ctx.insn.bits(32, 8))
                        } else {
                            ctx.operand(1, true)
                        };
                        if src == u32::MAX {
                            fail_case!("native MUFU uniform source");
                        } else {
                            if turns {
                                ctx.emit(
                                    0x1e00_0000_0000_0000
                                        | predicate
                                        | 250
                                        | (u64::from(src) << 8)
                                        | (0x40c9_0fdbu64 << 20),
                                );
                                src = 250;
                            }
                            let w = ctx.base(0x5080_0000_0000_0000)
                                | (u64::from(src) << 8)
                                | (u64::from(operation) << 20);
                            ctx.emit(w);
                        }
                    }
                }
            }
            0x526 => {
                // IPA.PASS / CONSTANT with the attribute indexed by a uniform register.
                let index_register = ctx.uniform_register(ctx.insn.bits(24, 8));
                if index_register == u32::MAX
                    || ctx.insn.bits(32, 8) != 255
                    || (ctx.insn.bits(76, 4) != 0 && ctx.insn.bits(76, 4) != 4)
                    || ctx.insn.bits(81, 3) != 7
                {
                    fail_case!("native indexed IPA mode");
                } else if index_register == 255 {
                    let w = ctx.base(0xe000_0000_0000_0000)
                        | (255u64 << 8)
                        | (255u64 << 20)
                        | (u64::from(ctx.insn.bits(64, 8)) << 30)
                        | (u64::from(ctx.insn.bits(78, 1)) << 55);
                    ctx.emit(w);
                } else {
                    // Maxwell IPA.IDX reads the whole byte address from the index register.
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x1c00_0000_0000_0000
                            | predicate
                            | 250
                            | (u64::from(index_register) << 8)
                            | (u64::from(ctx.insn.bits(64, 8) * 4) << 20),
                    );
                    let w = ctx.base(0xe000_0000_0000_0000)
                        | (250u64 << 8)
                        | (255u64 << 20)
                        | (u64::from(ctx.insn.bits(64, 8)) << 30)
                        | (1u64 << 38)
                        | (u64::from(ctx.insn.bits(78, 1)) << 55);
                    ctx.emit(w);
                }
            }
            0x326 => {
                // IPA.PASS / CONSTANT, default or centroid sample location.
                if ctx.insn.bits(32, 8) != 255
                    || ctx.insn.bits(76, 2) > 1
                    || ctx.insn.bits(79, 1) != 0
                    || ctx.insn.bits(81, 3) != 7
                {
                    fail_case!("native IPA interpolation mode");
                } else {
                    let w = ctx.base(0xe000_0000_0000_0000)
                        | (255u64 << 8)
                        | (255u64 << 20)
                        | (u64::from(ctx.insn.bits(64, 8)) << 30)
                        | (u64::from(ctx.insn.bits(76, 2)) << 52)
                        | (u64::from(ctx.insn.bits(78, 1)) << 55);
                    ctx.emit(w);
                }
            }
            0x21a => {
                // SGXT Rd, Ra, Rb: width in a register, clamped to 32 for BFE's control.
                if (ctx.insn.words[2] & !0x200u32) != 0
                    || (ctx.insn.words[1] & !0xffu32) != 0
                    || ctx.dest >= 255
                {
                    fail_case!("native register sign extend mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x3820_0000_0000_0000
                            | predicate
                            | 250
                            | (u64::from(ctx.insn.bits(32, 8)) << 8)
                            | (32u64 << 20)
                            | (7u64 << 39),
                    );
                    ctx.emit(
                        0x3848_0000_0000_0000 | predicate | 250 | (250u64 << 8) | (8u64 << 20),
                    );
                    let w = ctx.base(0x5c00_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (250u64 << 20)
                        | (u64::from(ctx.insn.bits(73, 1)) << 48);
                    ctx.emit(w);
                }
            }
            0x81a => {
                if (ctx.insn.words[2] & !0x200u32) != 0 || ctx.insn.words[1] > 32 || ctx.dest >= 255
                {
                    fail_case!("native sign extend mode");
                } else {
                    let w = ctx.base(0x3800_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.words[1] << 8) << 20)
                        | (u64::from(ctx.insn.bits(73, 1)) << 48);
                    ctx.emit(w);
                }
            }
            0x89a => {
                // USGXT[.U32] URd, URa, n, as 0x81a.
                let target = ctx.uniform_register(ctx.dest as u32);
                let source = ctx.uniform_register(ctx.insn.bits(24, 8));
                if (ctx.insn.words[2] & !0x200u32) != 0x0800_0000
                    || ctx.insn.words[1] > 32
                    || target == u32::MAX
                    || target == 255
                    || source == u32::MAX
                    || native_predicate != 7
                {
                    fail_case!("native uniform sign extend mode");
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x3800_0000_0000_0000
                            | predicate
                            | u64::from(target)
                            | (u64::from(source) << 8)
                            | (u64::from(ctx.insn.words[1] << 8) << 20)
                            | (u64::from(ctx.insn.bits(73, 1)) << 48),
                    );
                }
            }
            0x299 => {
                // USHF by a uniform amount, one register shifted (SHL/SHR, bit 75 wraps).
                let dst = ctx.uniform_register(ctx.insn.bits(16, 8));
                let low = ctx.uniform_register(ctx.insn.bits(24, 8));
                let shift = ctx.uniform_register(ctx.insn.bits(32, 8));
                let high = ctx.uniform_register(ctx.insn.bits(64, 8));
                let right = ctx.insn.bits(76, 1) != 0;
                let high_result = ctx.insn.bits(80, 1) != 0;
                if (ctx.insn.words[2] & !0xffu32) == 0x0800_1200
                    && (ctx.insn.words[1] & !0xffu32) == 0
                    && dst != u32::MAX
                    && dst != 255
                    && low != u32::MAX
                    && shift != u32::MAX
                    && high != u32::MAX
                {
                    // USHF.R.U64 URd, URlow, URs, URhigh: low word of URhigh:URlow >> URs.
                    ctx.right_shift_u64_low(dst, low, high, shift);
                } else if low == 255
                    && (ctx.insn.words[1] & !0xffu32) == 0
                    && dst != u32::MAX
                    && dst != 255
                    && shift != u32::MAX
                    && high != u32::MAX
                    && (ctx.insn.words[2] & !0x8ffu32) == 0x0801_1400
                    && (ctx.insn.words[3] & 0xc000_01ff) == 0
                {
                    // USHF.R.S32[.W].HI URd, URZ, URs, URhigh: signed right shift.
                    let wrap = ctx.insn.bits(75, 1) != 0;
                    let predicate = ctx.predicate;
                    if !wrap {
                        ctx.emit(
                            0x3820_0000_0000_0000
                                | predicate
                                | 250
                                | (u64::from(shift) << 8)
                                | (31u64 << 20)
                                | (7u64 << 39),
                        );
                    }
                    ctx.emit(
                        0x5c28_0000_0000_0000
                            | predicate
                            | u64::from(dst)
                            | (u64::from(high) << 8)
                            | (u64::from(if wrap { shift } else { 250 }) << 20)
                            | (1u64 << 39)
                            | (1u64 << 48),
                    );
                } else if dst == u32::MAX
                    || dst == 255
                    || low == u32::MAX
                    || shift == u32::MAX
                    || high == u32::MAX
                    || ctx.insn.bits(73, 2) != 3
                    || (ctx.insn.words[2] & !0x0001_18ffu32) != 0x0800_0600
                {
                    fail_case!("native uniform register shift mode");
                } else if high_result && low == 255 {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        (if right { 0x5c28_0000_0000_0000u64 } else { 0x5c48_0000_0000_0000u64 })
                            | predicate
                            | u64::from(dst)
                            | (u64::from(high) << 8)
                            | (u64::from(shift) << 20)
                            | (u64::from(ctx.insn.bits(75, 1)) << 39),
                    );
                } else if !high_result && high == 255 {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        (if right { 0x5c28_0000_0000_0000u64 } else { 0x5c48_0000_0000_0000u64 })
                            | predicate
                            | u64::from(dst)
                            | (u64::from(low) << 8)
                            | (u64::from(shift) << 20)
                            | (u64::from(ctx.insn.bits(75, 1)) << 39),
                    );
                } else {
                    fail_case!("native uniform funnel shift");
                }
            }
            0x499 => {
                let target = ctx.uniform_register(ctx.dest as u32);
                let shift = ctx.uniform_register(ctx.insn.bits(64, 8));
                if ctx.insn.bits(24, 8) != 63
                    || (ctx.insn.words[2] & !0x8ffu32) != 0x0801_0600
                    || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    || target == u32::MAX
                    || target == 255
                    || shift == u32::MAX
                {
                    fail_case!("native uniform immediate high-word shift mode");
                } else {
                    let imm = ctx.insn.words[1];
                    ctx.mov_imm(250, imm);
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x5c48_0000_0000_0000
                            | predicate
                            | u64::from(target)
                            | (250u64 << 8)
                            | (u64::from(shift) << 20)
                            | (u64::from(ctx.insn.bits(75, 1)) << 39),
                    );
                }
            }
            0x419 => {
                // SHF.L.U32.HI Rd, RZ, Rb, imm: W uses Rb & 31; otherwise min(Rb, 32).
                if ctx.insn.bits(24, 8) != 255
                    || (ctx.insn.words[2] & !0x8ffu32) != 0x0001_0600
                    || (ctx.insn.bits(75, 1) == 0 && (ctx.insn.words[3] & 0xc000_01ff) != 0)
                {
                    fail_case!("native funnel shift immediate mode");
                } else {
                    let imm = ctx.insn.words[1];
                    ctx.mov_imm(250, imm);
                    let w = ctx.base(0x5c48_0000_0000_0000)
                        | (250u64 << 8)
                        | (u64::from(ctx.insn.bits(64, 8)) << 20)
                        | (u64::from(ctx.insn.bits(75, 1)) << 39);
                    ctx.emit(w);
                }
            }
            0x805 => {
                // CS2R SRZ.
                if ctx.insn.bits(72, 8) != 255 || ctx.insn.bits(80, 1) == 0 || ctx.dest >= 249 {
                    fail_case!("native special-register read");
                } else {
                    let dest_u32 = ctx.dest as u32;
                    ctx.mov_imm(dest_u32, 0);
                    ctx.mov_imm(dest_u32 + 1, 0);
                }
            }
            0x845 | 0x906 => {
                let round_up = opcode == 0x906;
                if opcode == 0x906
                    && ctx.insn.bits(24, 8) == 0
                    && (ctx.insn.words[3] & 0xc000_01ff) == 0
                    && (ctx.insn.words[2] & !0x1c00u32) == 0x0020_0000
                    && ctx.insn.bits(75, 2) == 1
                {
                    // I2F.F16.U32/S32 immediate, format at 75-76. Only round to nearest.
                    let imm = ctx.insn.words[1];
                    ctx.mov_imm(250, imm);
                    let w = ctx.base(0x5cb8_0000_0000_0000)
                        | (1u64 << 8)
                        | (2u64 << 10)
                        | (u64::from(ctx.insn.bits(74, 1)) << 13)
                        | (250u64 << 20);
                    ctx.emit(w);
                } else if ctx.insn.bits(24, 8) != 0
                    || (ctx.insn.words[3] & 0xc000_01ff) != 0
                    || (ctx.insn.words[2] & !0xc400u32) != 0x0020_1000
                {
                    fail_case!("native immediate integer-to-float conversion mode");
                } else if ctx.insn.words[2] != if round_up { 0x0020_9000 } else { 0x0020_d000 } {
                    let imm = ctx.insn.words[1];
                    ctx.mov_imm(250, imm);
                    let w = ctx.base(0x5cb8_0000_0000_0000)
                        | (2u64 << 8)
                        | (2u64 << 10)
                        | (u64::from(ctx.insn.bits(74, 1)) << 13)
                        | (250u64 << 20)
                        | (u64::from(ctx.insn.bits(78, 2)) << 39);
                    ctx.emit(w);
                } else {
                    let value = ctx.insn.words[1];
                    let mut converted = 0u32;
                    if value != 0 {
                        let shift = value.leading_zeros();
                        let normalized = value << shift;
                        converted = ((127 + 31 - shift) << 23) | ((normalized >> 8) & 0x7f_ffff);
                        converted += u32::from(round_up && (normalized & 255) != 0);
                    }
                    let dest_u32 = ctx.dest as u32;
                    ctx.mov_imm(dest_u32, converted);
                }
            }
            0x306 | 0xd06 => {
                // I2F.{F16,F32}.{U,S}{8,16,32} (0xd06: uniform source).
                let source = if opcode == 0xd06 {
                    ctx.uniform_register(ctx.insn.bits(32, 8))
                } else {
                    ctx.insn.bits(32, 8)
                };
                let is_signed = u64::from(ctx.insn.bits(74, 1));
                let float_format = ctx.insn.bits(75, 2);
                let int_format = ctx.insn.bits(84, 2);
                let rounding = ctx.insn.bits(78, 2);
                let selector = ctx.insn.bits(60, 2);
                let mode = ctx.insn.words[2] & !if opcode == 0xd06 { 0x0800_0000 } else { 0 };
                if (float_format != 1 && float_format != 2)
                    || int_format == 3
                    || ctx.insn.bits(91, 1) != u32::from(opcode == 0xd06)
                    || (mode & !(0x400u32 | 0x1800 | 0xc000 | 0x30_0000)) != 0
                {
                    fail_case!("native integer-to-float conversion mode");
                } else if int_format == 2 {
                    if ctx.insn.bits(24, 8) != 0
                        || (ctx.insn.words[1] & !0xffu32) != 0
                        || (ctx.insn.words[3] & 0xc000_01ff) != 0
                        || (opcode == 0xd06 && source == u32::MAX)
                        || (rounding != 0
                            && !(float_format == 2 && is_signed != 0 && rounding == 2))
                    {
                        fail_case!("native integer-to-float conversion mode");
                    } else {
                        let w = ctx.base(0x5cb8_0000_0000_0000)
                            | (u64::from(float_format) << 8)
                            | (2u64 << 10)
                            | (is_signed << 13)
                            | (u64::from(source) << 20)
                            | (u64::from(rounding) << 39);
                        ctx.emit(w);
                    }
                } else if rounding != 0
                    || (int_format == 1 && selector > 1)
                    || (ctx.insn.words[1] & 0xcfff_ff00) != 0
                    || source == u32::MAX
                    || (opcode == 0xd06
                        && (ctx.insn.bits(24, 8) != 0 || (ctx.insn.words[3] & 0xc000_01ff) != 0))
                {
                    fail_case!("native integer-to-float conversion mode");
                } else {
                    let sel = if int_format == 0 { selector } else { selector * 2 };
                    let w = ctx.base(0x5cb8_0000_0000_0000)
                        | (u64::from(float_format) << 8)
                        | (u64::from(int_format) << 10)
                        | (is_signed << 13)
                        | (u64::from(source) << 20)
                        | (u64::from(sel) << 41);
                    ctx.emit(w);
                }
            }
            0x245 | 0xa45 | 0xc45 => {
                // I2FP.F32.U32.
                if (ctx.insn.words[2]
                    & !(0x400u32
                        | 0xc000
                        | if opcode == 0xc45 || opcode == 0xa45 { 0x0800_0000 } else { 0 }))
                    != 0x0020_1000
                {
                    fail_case!("native packed integer-to-float format");
                } else {
                    let src = ctx.operand(1, false);
                    let w = ctx.base(0x5cb8_0000_0000_0000)
                        | (2u64 << 8)
                        | (2u64 << 10)
                        | (u64::from(ctx.insn.bits(74, 1)) << 13)
                        | (u64::from(src) << 20)
                        | (u64::from(ctx.insn.bits(78, 2)) << 39);
                    ctx.emit(w);
                }
            }
            0x207 | 0x807 | 0xa07 | 0xc07 | 0x208 | 0x808 | 0xa08 | 0xc08 => {
                // Bitwise SEL / FSEL.
                let floating = (opcode & 0x1ff) == 0x008;
                let a = ctx.operand(0, floating);
                let b = ctx.operand(1, floating);
                let w = ctx.base(0x5ca0_0000_0000_0000)
                    | (u64::from(a) << 8)
                    | (u64::from(b) << 20)
                    | (u64::from(ctx.insn.bits(87, 3)) << 39)
                    | (u64::from(ctx.insn.bits(90, 1)) << 42);
                ctx.emit(w);
            }
            0x20a | 0x80a | 0xa0a | 0xc0a => {
                // FSET.BF, combined with Pc (bits 87-90) by bits 74-75 (0xc0a: uniform b).
                if ctx.insn.bits(64, 8) != 0
                    || ctx.insn.bits(74, 2) == 3
                    || ctx.insn.bits(81, 6) != 0
                    || (opcode != 0xc0a && opcode != 0xa0a && ctx.insn.bits(91, 1) != 0)
                {
                    fail_case!("native floating comparison output mode");
                } else {
                    let a = ctx.operand(0, true);
                    let b = ctx.operand(1, true);
                    let w = ctx.base(0x5800_0000_0000_0000)
                        | (u64::from(a) << 8)
                        | (u64::from(b) << 20)
                        | (u64::from(ctx.insn.bits(87, 4)) << 39)
                        | (u64::from(ctx.insn.bits(74, 2)) << 45)
                        | (u64::from(ctx.insn.bits(76, 4)) << 48)
                        | (1u64 << 52)
                        | (u64::from(ctx.insn.bits(80, 1)) << 55);
                    ctx.emit(w);
                }
            }
            0x234 | 0x434 | 0x634 => {
                // HSETP2 with register, immediate half pair, or constant buffer.
                let mut source: u64 = 250u64 << 20;
                let mut emit_hsetp2 = true;
                if opcode == 0x234 {
                    if (ctx.insn.words[1] & 0x0fff_ff00) != 0 || ctx.insn.bits(64, 5) != 0 {
                        fail_case!("native half comparison mode");
                        emit_hsetp2 = false;
                    } else {
                        source = (u64::from(ctx.insn.bits(32, 8)) << 20)
                            | (u64::from(ctx.insn.bits(60, 2)) << 28)
                            | (u64::from(ctx.insn.bits(62, 1)) << 30)
                            | (u64::from(ctx.insn.bits(63, 1)) << 31);
                    }
                } else if opcode == 0x634 {
                    if ctx.insn.bits(64, 5) != 0 {
                        fail_case!("native half comparison mode");
                        emit_hsetp2 = false;
                    } else if ctx.materialize(2, 255, 250, false, false) == 255 {
                        emit_hsetp2 = false;
                    } else {
                        source |= (u64::from(ctx.insn.bits(60, 2)) << 28)
                            | (u64::from(ctx.insn.bits(62, 1)) << 30)
                            | (u64::from(ctx.insn.bits(63, 1)) << 31);
                    }
                } else {
                    let imm = ctx.insn.words[1];
                    ctx.mov_imm(250, imm);
                }
                if emit_hsetp2 {
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x5d20_0000_0000_0000
                            | predicate
                            | u64::from(ctx.insn.bits(84, 3))
                            | (u64::from(ctx.insn.bits(81, 3)) << 3)
                            | (u64::from(ctx.insn.bits(80, 1)) << 6)
                            | (u64::from(ctx.insn.bits(24, 8)) << 8)
                            | source
                            | (u64::from(ctx.insn.bits(76, 4)) << 35)
                            | (u64::from(ctx.insn.bits(87, 3)) << 39)
                            | (u64::from(ctx.insn.bits(90, 1)) << 42)
                            | (u64::from(ctx.insn.bits(72, 1)) << 43)
                            | (u64::from(ctx.insn.bits(73, 1)) << 44)
                            | (u64::from(ctx.insn.bits(69, 2)) << 45)
                            | (u64::from(ctx.insn.bits(74, 2)) << 47)
                            | (u64::from(ctx.insn.bits(71, 1)) << 49),
                    );
                }
            }
            0x20b | 0x80b | 0xa0b | 0xc0b | 0x20c | 0x80c | 0xa0c | 0xc0c => {
                // FSETP / ISETP.
                let floating = (opcode & 0x1ff) == 0xb;
                if !floating && ctx.insn.bits(72, 1) != 0 {
                    // ISETP.EX (bit 72): high-word half of a 64-bit compare.
                    let compare = ctx.insn.bits(76, 3);
                    let destination = ctx.insn.bits(81, 3);
                    let destination_b = ctx.insn.bits(84, 3);
                    let low = ctx.insn.bits(68, 4);
                    let accumulate = ctx.insn.bits(87, 4);
                    let combine = ctx.insn.bits(74, 2);
                    if compare == 0 || compare == 7 || combine == 3 {
                        fail_case!("native extended integer comparison mode");
                    } else {
                        let a = ctx.operand(0, false);
                        let b = ctx.operand(1, false);
                        let mut temporary = 0u32;
                        let guard_idx = ctx.insn.bits(12, 3);
                        while temporary == destination
                            || temporary == destination_b
                            || temporary == (low & 7)
                            || temporary == (accumulate & 7)
                            || temporary == guard_idx
                        {
                            temporary += 1;
                        }
                        let mask = 1u32 << temporary;
                        let predicate = ctx.predicate;
                        let is_signed = ctx.insn.bits(73, 1);
                        ctx.emit(
                            0x38e8_0000_0007_0000 | 253 | (255u64 << 8) | (u64::from(mask) << 20),
                        );
                        let isetp = |op: u32, input: u32, comb: u32| -> u64 {
                            0x5b60_0000_0000_0000
                                | predicate
                                | 7
                                | (u64::from(temporary) << 3)
                                | (u64::from(a) << 8)
                                | (u64::from(b) << 20)
                                | (u64::from(input & 7) << 39)
                                | (u64::from(input >> 3) << 42)
                                | (u64::from(comb) << 45)
                                | (u64::from(is_signed) << 48)
                                | (u64::from(op) << 49)
                        };
                        const AND: u32 = 0;
                        const OR: u32 = 1;
                        const LT: u32 = 1;
                        const EQ: u32 = 2;
                        const GT: u32 = 4;
                        const NE: u32 = 5;
                        if compare == EQ {
                            ctx.emit(isetp(EQ, low, AND));
                        } else if compare == NE {
                            ctx.emit(isetp(NE, low, OR));
                        } else {
                            ctx.emit(isetp(EQ, low, AND));
                            ctx.emit(isetp(if compare <= 3 { LT } else { GT }, temporary, OR));
                        }
                        ctx.emit(
                            0x5090_0000_0000_0000
                                | predicate
                                | u64::from(destination_b)
                                | (u64::from(destination) << 3)
                                | (u64::from(temporary) << 12)
                                | (7u64 << 29)
                                | (u64::from(accumulate & 7) << 39)
                                | (u64::from(accumulate >> 3) << 42)
                                | (u64::from(combine) << 45),
                        );
                        ctx.emit(0x38f0_0000_0007_0000 | (253u64 << 8) | (u64::from(mask) << 20));
                    }
                } else {
                    let a = ctx.operand(0, floating);
                    let b = ctx.operand(1, floating);
                    let combine = ctx.insn.bits(74, 2);
                    if combine > 2 {
                        fail_case!("native predicate combination");
                    } else {
                        let mut out = (if floating {
                            0x5bb0_0000_0000_0000u64
                        } else {
                            0x5b60_0000_0000_0000u64
                        }) | ctx.predicate
                            | u64::from(ctx.insn.bits(84, 3))
                            | (u64::from(ctx.insn.bits(81, 3)) << 3)
                            | (u64::from(a) << 8)
                            | (u64::from(b) << 20)
                            | (u64::from(ctx.insn.bits(87, 3)) << 39)
                            | (u64::from(ctx.insn.bits(90, 1)) << 42)
                            | (u64::from(combine) << 45);
                        if floating {
                            out |= (u64::from(ctx.insn.bits(80, 1)) << 47)
                                | (u64::from(ctx.insn.bits(76, 4)) << 48);
                        } else {
                            out |= (u64::from(ctx.insn.bits(73, 1)) << 48)
                                | (u64::from(ctx.insn.bits(76, 3)) << 49);
                        }
                        ctx.emit(out);
                    }
                }
            }
            0x212 | 0x812 | 0xa12 | 0xc12 => {
                // LOP3.LUT, any table, optional P = (result != 0).
                let lut = ctx.insn.bits(72, 8);
                let pred_target = ctx.insn.bits(81, 3);
                if ctx.insn.bits(80, 1) != 0
                    || ctx.insn.bits(87, 4) != 15
                    || (opcode == 0x212 && ctx.insn.bits(40, 24) != 0)
                    || (opcode == 0xa12 && ctx.insn.bits(62, 2) != 0)
                {
                    fail_case!("native LUT/predicate mode");
                } else {
                    let b = if opcode == 0x212 {
                        ctx.insn.bits(32, 8)
                    } else if opcode == 0x812 {
                        let imm = ctx.insn.words[1];
                        ctx.mov_imm(251, imm);
                        251u32
                    } else if opcode == 0xc12 {
                        ctx.uniform_register(ctx.insn.bits(32, 8))
                    } else {
                        ctx.operand(1, false)
                    };
                    if opcode == 0xc12 && b == u32::MAX {
                        fail_case!("native uniform logic source");
                    } else {
                        let a = ctx.insn.bits(24, 8);
                        let c = ctx.insn.bits(64, 8);
                        let w = ctx.base(0x5be0_0000_0000_0000)
                            | (u64::from(a) << 8)
                            | (u64::from(b) << 20)
                            | (u64::from(lut) << 28)
                            | (u64::from(if pred_target == 7 { 0u32 } else { 3 }) << 36)
                            | (u64::from(c) << 39)
                            | (u64::from(pred_target) << 48);
                        ctx.emit(w);
                    }
                }
            }
            0x213 | 0xa13 | 0xc13 => {
                // IABS: max(x, 0 - x), signed.
                if (ctx.insn.words[2]
                    & !if opcode == 0xc13 || opcode == 0xa13 { 0x0800_0000u32 } else { 0 })
                    != 0
                {
                    fail_case!("native integer absolute mode");
                } else {
                    let source = ctx.operand(1, false);
                    let predicate = ctx.predicate;
                    ctx.emit(
                        0x5c10_0000_0000_0000
                            | predicate
                            | 250
                            | (255u64 << 8)
                            | (u64::from(source) << 20)
                            | (1u64 << 48),
                    );
                    let w = ctx.base(0x5c20_0000_0000_0000)
                        | (u64::from(source) << 8)
                        | (250u64 << 20)
                        | (15u64 << 39)
                        | (1u64 << 48);
                    ctx.emit(w);
                }
            }
            0x217 | 0x817 | 0xa17 | 0xc17 => {
                // IMNMX register, immediate, cbuf or uniform operand.
                if (ctx.insn.words[2]
                    & !(0x0400_0200u32
                        | if opcode == 0xc17 || opcode == 0xa17 { 0x0800_0000 } else { 0 }))
                    != 0x0380_0000
                    || (opcode != 0xa17 && opcode != 0x817 && ctx.insn.words[1] > 255)
                    || (opcode == 0xa17 && ctx.insn.bits(62, 2) != 0)
                {
                    fail_case!("native integer min/max mode");
                } else {
                    // Immediate is a signed 20-bit value: 19 bits at 20, sign in bit 56.
                    let short_immediate = opcode == 0x817
                        && (ctx.insn.words[1] <= 0x7_ffff || ctx.insn.words[1] >= 0xfff8_0000);
                    if opcode == 0x817 && !short_immediate {
                        let imm = ctx.insn.words[1];
                        ctx.mov_imm(251, imm);
                    }
                    let source = if opcode == 0xc17 {
                        ctx.uniform_register(ctx.insn.words[1])
                    } else if opcode == 0xa17 {
                        ctx.operand(1, false)
                    } else if opcode == 0x817 {
                        if short_immediate { ctx.insn.words[1] & 0x7_ffff } else { 251 }
                    } else {
                        ctx.insn.words[1]
                    };
                    if source == u32::MAX {
                        fail_case!("native uniform min/max operand");
                    } else {
                        let w = ctx.base(if short_immediate {
                            0x3820_0000_0000_0000
                        } else {
                            0x5c20_0000_0000_0000
                        }) | (u64::from(ctx.insn.bits(24, 8)) << 8)
                            | (u64::from(source) << 20)
                            | (u64::from(if short_immediate {
                                ctx.insn.words[1] >> 31
                            } else {
                                0
                            }) << 56)
                            | (u64::from(ctx.insn.bits(87, 4)) << 39)
                            | (u64::from(ctx.insn.bits(73, 1)) << 48);
                        ctx.emit(w);
                    }
                }
            }
            0x819 => {
                // SHF.HI, immediate shift.
                let is_signed = ctx.insn.bits(73, 2) == 2;
                let wrapped_right_32_hi = (ctx.insn.words[2] & !0x2ffu32) == 0x0001_1c00;
                if wrapped_right_32_hi && ctx.insn.bits(24, 8) == 255 {
                    let w = ctx.base(0x3828_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(64, 8)) << 8)
                        | (u64::from(ctx.insn.words[1] & 31) << 20)
                        | (u64::from(is_signed) << 48);
                    ctx.emit(w);
                } else if ctx.insn.words[2] == 0x0000_0eff {
                    // SHF.L.U32.W low word with a zero high word.
                    let w = ctx.base(0x3848_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.words[1] & 31) << 20);
                    ctx.emit(w);
                } else if ctx.insn.bits(80, 1) == 0
                    && ctx.insn.bits(76, 1) != 0
                    && ctx.insn.bits(73, 2) == 1
                    && ctx.insn.bits(75, 1) == 0
                    && ctx.insn.words[1] <= 32
                {
                    // SHF.R.U64 funnel for shifts up to 32.
                    let w = ctx.base(0x38f8_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.words[1]) << 20)
                        | (u64::from(ctx.insn.bits(64, 8)) << 39);
                    ctx.emit(w);
                } else if ctx.insn.bits(80, 1) == 0
                    && ctx.insn.bits(76, 1) == 0
                    && ctx.insn.bits(64, 8) == 255
                    && ctx.insn.bits(73, 2) == 3
                    && ctx.insn.bits(75, 1) == 0
                    && ctx.insn.words[1] <= 32
                {
                    let w = ctx.base(0x3848_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.words[1]) << 20);
                    ctx.emit(w);
                } else if ctx.insn.bits(80, 1) == 0
                    && ctx.insn.bits(76, 1) != 0
                    && ctx.insn.bits(64, 8) == 255
                    && (ctx.insn.bits(73, 2) == 3 || is_signed)
                    && ctx.insn.bits(75, 1) == 0
                    && ctx.insn.words[1] <= 32
                {
                    // SHF.R low word with a zero high word: logical right shift.
                    let w = ctx.base(0x3828_0000_0000_0000)
                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                        | (u64::from(ctx.insn.words[1]) << 20);
                    ctx.emit(w);
                } else {
                    let u64_left = ctx.insn.bits(73, 2) == 1 && ctx.insn.bits(76, 1) == 0;
                    if (ctx.insn.bits(73, 2) != 3 && !is_signed && !u64_left)
                        || ctx.insn.bits(75, 1) != 0
                        || ctx.insn.bits(80, 1) == 0
                        || ctx.insn.words[1] > 32
                    {
                        fail_case!("native funnel-shift mode");
                    } else {
                        let low = ctx.insn.bits(24, 8);
                        let high = ctx.insn.bits(64, 8);
                        let shift = ctx.insn.words[1];
                        if ctx.insn.bits(76, 1) != 0 {
                            if low != 255 {
                                fail_case!("native nonzero low right-shift word");
                            } else {
                                let w = ctx.base(0x3828_0000_0000_0000)
                                    | (u64::from(high) << 8)
                                    | (u64::from(shift) << 20)
                                    | (u64::from(is_signed) << 48);
                                ctx.emit(w);
                            }
                        } else if is_signed {
                            fail_case!("native signed left funnel shift");
                        } else {
                            let w = ctx.base(0x36f8_0000_0000_0000)
                                | (u64::from(low) << 8)
                                | (u64::from(high) << 39)
                                | (u64::from(shift) << 20);
                            ctx.emit(w);
                        }
                    }
                }
            }
            0x211 | 0x811 | 0xa11 | 0xc11 => {
                // LEA (0xa11: cbuf, 0xc11: uniform Rb).
                if ctx.insn.bits(80, 1) != 0 {
                    // LEA.HI Rd, Ra, Rb (or imm 0x811), Rc, s.
                    let extended = ctx.insn.bits(74, 1) != 0;
                    let high = ctx.insn.bits(64, 8);
                    if ctx.insn.bits(72, 1) != 0
                        || ctx.insn.bits(81, 3) != 7
                        || (high != 255 && ctx.insn.bits(73, 1) != 0)
                        || (opcode == 0x211
                            && (ctx.insn.bits(62, 1) != 0
                                || (ctx.insn.bits(63, 1) != 0 && extended)))
                        || (opcode == 0xa11 && ctx.insn.bits(62, 2) != 0)
                        || (opcode == 0xc11 && (ctx.insn.words[1] & !0x3fu32) != 0)
                    {
                        fail_case!("native high effective address mode");
                    } else {
                        let mut b = if opcode == 0xc11 {
                            ctx.uniform_register(ctx.insn.bits(32, 8))
                        } else if opcode == 0xa11 {
                            ctx.operand(1, false)
                        } else {
                            ctx.insn.bits(32, 8)
                        };
                        if b == u32::MAX {
                            fail_case!("native uniform LEA register");
                        } else {
                            if opcode == 0x811 {
                                b = if ctx.insn.words[1] != 0 { 251 } else { 255 };
                                if b == 251 {
                                    let imm = ctx.insn.words[1];
                                    ctx.mov_imm(251, imm);
                                }
                            }
                            let shift = (u64::from(32 - ctx.insn.bits(75, 5)) << 20)
                                | (u64::from(ctx.insn.bits(73, 1)) << 48);
                            let ra = ctx.insn.bits(24, 8);
                            let s_bits = ctx.insn.bits(75, 5);
                            let emit_high_word = |ctx: &mut LoweringCtx<'_>, target: u64| {
                                if high == 255 {
                                    ctx.emit(
                                        target
                                            | 0x3828_0000_0000_0000
                                            | (u64::from(ra) << 8)
                                            | shift,
                                    );
                                } else {
                                    ctx.emit(
                                        target
                                            | 0x36f8_0000_0000_0000
                                            | (u64::from(ra) << 8)
                                            | (u64::from(high) << 39)
                                            | (u64::from(s_bits) << 20),
                                    );
                                }
                            };
                            if b == 255 && !extended {
                                let tgt = ctx.base(0);
                                emit_high_word(&mut ctx, tgt);
                            } else {
                                let predicate = ctx.predicate;
                                emit_high_word(&mut ctx, predicate | 250);
                                if extended {
                                    ctx.mov_imm(252, 1);
                                    ctx.emit(
                                        0x5ca0_0000_0000_0000
                                            | predicate
                                            | 252
                                            | (252u64 << 8)
                                            | (255u64 << 20)
                                            | (u64::from(ctx.insn.bits(87, 3)) << 39)
                                            | (u64::from(ctx.insn.bits(90, 1)) << 42),
                                    );
                                    ctx.emit(
                                        0x5c10_0000_0000_0000
                                            | predicate
                                            | 250
                                            | (250u64 << 8)
                                            | (252u64 << 20),
                                    );
                                }
                                let neg_b = if opcode == 0x211 { ctx.insn.bits(63, 1) } else { 0 };
                                let w = ctx.base(0x5c10_0000_0000_0000)
                                    | (250u64 << 8)
                                    | (u64::from(b) << 20)
                                    | (u64::from(neg_b) << 48);
                                ctx.emit(w);
                            }
                        }
                    }
                } else {
                    // Optional carry out (bits 81-83) is the low half of a 64-bit address.
                    let carry_out = ctx.insn.bits(81, 3);
                    if ctx.insn.bits(72, 1) != 0
                        || ctx.insn.bits(74, 1) != 0
                        || ctx.insn.bits(80, 1) != 0
                        || (carry_out != 7
                            && ((opcode != 0x811 && ctx.insn.bits(63, 1) != 0)
                                || (rewritten_uniform && opcode != 0x211)))
                        || ((opcode == 0x211 || opcode == 0xa11) && ctx.insn.bits(62, 1) != 0)
                        || (opcode == 0xc11 && (ctx.insn.words[1] & !0x8000_003fu32) != 0)
                    {
                        fail_case!("native LEA carry/high mode");
                    } else {
                        let mut b = if opcode == 0xc11 {
                            ctx.uniform_register(ctx.insn.bits(32, 8))
                        } else if opcode == 0xa11 {
                            ctx.operand(1, false)
                        } else {
                            ctx.insn.bits(32, 8)
                        };
                        if b == u32::MAX {
                            fail_case!("native uniform LEA register");
                        } else {
                            if opcode == 0x811 {
                                let imm = ctx.insn.words[1];
                                ctx.mov_imm(251, imm);
                                b = 251;
                            }
                            let predicate = ctx.predicate;
                            if opcode == 0xa11 && carry_out != 7 {
                                ctx.emit(
                                    0x5c18_0000_0000_0000
                                        | predicate
                                        | 250
                                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                        | (u64::from(b) << 20)
                                        | (u64::from(ctx.insn.bits(75, 5)) << 39),
                                );
                                if ctx.dest != 255 {
                                    let w = ctx.base(0x5c98_0000_0000_0000)
                                        | (15u64 << 39)
                                        | (250u64 << 20);
                                    ctx.emit(w);
                                }
                                ctx.emit(
                                    0x5b60_0000_0000_0000
                                        | predicate
                                        | 7
                                        | (u64::from(carry_out) << 3)
                                        | (250u64 << 8)
                                        | (u64::from(b) << 20)
                                        | (7u64 << 39)
                                        | (1u64 << 49),
                                );
                            } else if carry_out != 7 {
                                let target =
                                    if rewritten_uniform { 6 - carry_out } else { carry_out };
                                let mask = 1u32 << target;
                                let saved = if guarded_uniform { 252u32 } else { 253 };
                                ctx.emit(
                                    0x5c18_0000_0000_0000
                                        | predicate
                                        | 250
                                        | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                        | (u64::from(b) << 20)
                                        | (u64::from(ctx.insn.bits(75, 5)) << 39),
                                );
                                if rewritten_uniform {
                                    ctx.emit(
                                        0x38e8_0000_0007_0000
                                            | u64::from(saved)
                                            | (255u64 << 8)
                                            | (u64::from(mask) << 20),
                                    );
                                }
                                if rewritten_uniform && guarded_uniform {
                                    ctx.emit(
                                        0x38f0_0000_0007_0000
                                            | (239u64 << 8)
                                            | (u64::from(mask) << 20),
                                    );
                                }
                                ctx.emit(
                                    0x5b60_0000_0000_0000
                                        | predicate
                                        | 7
                                        | (u64::from(target) << 3)
                                        | (250u64 << 8)
                                        | (u64::from(b) << 20)
                                        | (7u64 << 39)
                                        | (1u64 << 49),
                                );
                                if rewritten_uniform {
                                    ctx.emit(
                                        0x38e8_0000_0007_0000
                                            | 239
                                            | (239u64 << 8)
                                            | (u64::from(mask) << 20),
                                    );
                                    ctx.emit(
                                        0x38f0_0000_0007_0000
                                            | (u64::from(saved) << 8)
                                            | (u64::from(mask) << 20),
                                    );
                                }
                                let w = ctx.base(0x5c98_0000_0000_0000)
                                    | (15u64 << 39)
                                    | (250u64 << 20);
                                ctx.emit(w);
                            } else {
                                let neg_b = if opcode != 0x811 { ctx.insn.bits(63, 1) } else { 0 };
                                let w = ctx.base(0x5c18_0000_0000_0000)
                                    | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                    | (u64::from(b) << 20)
                                    | (u64::from(ctx.insn.bits(75, 5)) << 39)
                                    | (u64::from(neg_b) << 48);
                                ctx.emit(w);
                            }
                        }
                    }
                }
            }
            0x210 | 0x810 | 0xa10 | 0xc10 => {
                // IADD3.
                let predicate = ctx.predicate;
                if rewritten_uniform
                    && opcode == 0x210
                    && ctx.insn.bits(74, 1) != 0
                    && ctx.insn.bits(81, 6) == 0x3f
                {
                    if (ctx.insn.words[2] & !0x0781_e0ffu32) != 0x007e_0400
                        || (ctx.insn.words[1] & !0xffu32) != 0
                    {
                        fail_case!("native uniform extended add mode");
                    } else {
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 250
                                | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                | (u64::from(ctx.insn.bits(32, 8)) << 20),
                        );
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 250
                                | (250u64 << 8)
                                | (u64::from(ctx.insn.bits(64, 8)) << 20),
                        );
                        let mut mask = 0u32;
                        for bit in [77u32, 87u32] {
                            let source = ctx.insn.bits(bit, 3);
                            if source != 7 {
                                mask |= 1u32 << (6 - source);
                            }
                        }
                        let saved = if guarded_uniform { 254u32 } else { 253 };
                        let saved_mask = if guarded_uniform { mask & !guard_mask } else { mask };
                        ctx.emit(
                            0x38e8_0000_0007_0000
                                | u64::from(saved)
                                | (255u64 << 8)
                                | (u64::from(saved_mask) << 20),
                        );
                        ctx.emit(0x38f0_0000_0007_0000 | (239u64 << 8) | (u64::from(mask) << 20));
                        ctx.mov_imm(252, 1);
                        for bit in [77u32, 87u32] {
                            let source = ctx.insn.bits(bit, 3);
                            ctx.emit(
                                0x5ca0_0000_0000_0000
                                    | predicate
                                    | 251
                                    | (252u64 << 8)
                                    | (255u64 << 20)
                                    | (u64::from(if source == 7 { 7 } else { 6 - source }) << 39)
                                    | (u64::from(ctx.insn.bits(bit + 3, 1)) << 42),
                            );
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (250u64 << 8)
                                    | (251u64 << 20),
                            );
                        }
                        ctx.emit(
                            0x38f0_0000_0007_0000
                                | (u64::from(saved) << 8)
                                | (u64::from(saved_mask) << 20),
                        );
                        let w = ctx.base(0x5c98_0000_0000_0000) | (15u64 << 39) | (250u64 << 20);
                        ctx.emit(w);
                    }
                } else if rewritten_uniform && opcode == 0x210 && ctx.insn.bits(81, 6) != 0x3f {
                    let first = ctx.insn.bits(81, 3);
                    let second = ctx.insn.bits(84, 3);
                    if guarded_uniform
                        || (ctx.insn.words[2] & !0x007e_00ffu32) != 0x0781_e000
                        || (ctx.insn.words[1] & !0xffu32) != 0
                        || (first != 7 && first == second)
                    {
                        fail_case!("native uniform add carry mode");
                    } else {
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 250
                                | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                | (u64::from(ctx.insn.bits(32, 8)) << 20)
                                | (1u64 << 47),
                        );
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 251
                                | (255u64 << 8)
                                | (255u64 << 20)
                                | (1u64 << 43),
                        );
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 250
                                | (250u64 << 8)
                                | (u64::from(ctx.insn.bits(64, 8)) << 20)
                                | (1u64 << 47),
                        );
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 251
                                | (251u64 << 8)
                                | (255u64 << 20)
                                | (1u64 << 43),
                        );
                        let mask = (if first == 7 { 0u32 } else { 1u32 << (6 - first) })
                            | (if second == 7 { 0u32 } else { 1u32 << (6 - second) });
                        ctx.save_predicate(mask);
                        let w = ctx.base(0x5c98_0000_0000_0000) | (15u64 << 39) | (250u64 << 20);
                        ctx.emit(w);
                        for output in 0..2u32 {
                            let target = if output != 0 { second } else { first };
                            if target == 7 {
                                continue;
                            }
                            ctx.mov_imm(252, output + 1);
                            ctx.emit(
                                0x5b60_0000_0000_0000
                                    | predicate
                                    | 7
                                    | (u64::from(6 - target) << 3)
                                    | (251u64 << 8)
                                    | (252u64 << 20)
                                    | (7u64 << 39)
                                    | (6u64 << 49),
                            );
                        }
                        ctx.emit(
                            0x38e8_0000_0007_0000 | 239 | (239u64 << 8) | (u64::from(mask) << 20),
                        );
                        ctx.restore_predicate(mask);
                    }
                } else if (opcode == 0x210 || opcode == 0x810)
                    && ctx.insn.bits(64, 8) == 255
                    && ctx.insn.bits(73, 1) == 0
                    && ctx.insn.bits(75, 2) == 0
                    && ctx.insn.bits(84, 3) == 7
                    && ctx.insn.bits(77, 4) == 15
                    && ctx.insn.bits(72, 1) == 0
                    && ((ctx.insn.bits(81, 3) != 7) != (ctx.insn.bits(74, 1) != 0))
                    && (opcode == 0x810 || ctx.insn.bits(63, 1) == 0)
                {
                    // 64-bit adds: IADD3 with a carry-out predicate, or IADD3.X with carry-in.
                    let carry_in = ctx.insn.bits(74, 1) != 0;
                    let carry_out = ctx.insn.bits(81, 3);
                    let a = ctx.insn.bits(24, 8);
                    if opcode == 0x210 && (ctx.insn.words[1] & !0xffu32) != 0 {
                        fail_case!("native integer carry mode");
                    } else {
                        if opcode == 0x810 {
                            ctx.emit(
                                0x1c00_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (u64::from(a) << 8)
                                    | (u64::from(ctx.insn.words[1]) << 20),
                            );
                        } else {
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (u64::from(a) << 8)
                                    | (u64::from(ctx.insn.bits(32, 8)) << 20),
                            );
                        }
                        if !carry_in {
                            let target = if rewritten_uniform { 6 - carry_out } else { carry_out };
                            let mask = 1u32 << target;
                            if rewritten_uniform {
                                ctx.save_predicate(mask);
                            }
                            ctx.emit(
                                0x5b60_0000_0000_0000
                                    | predicate
                                    | 7
                                    | (u64::from(target) << 3)
                                    | (250u64 << 8)
                                    | (u64::from(a) << 20)
                                    | (7u64 << 39)
                                    | (1u64 << 49),
                            );
                            if rewritten_uniform {
                                ctx.emit(
                                    0x38e8_0000_0007_0000
                                        | 239
                                        | (239u64 << 8)
                                        | (u64::from(mask) << 20),
                                );
                                ctx.restore_predicate(mask);
                            }
                            let w =
                                ctx.base(0x5c98_0000_0000_0000) | (15u64 << 39) | (250u64 << 20);
                            ctx.emit(w);
                        } else {
                            let condition = ctx.insn.bits(87, 3);
                            let source = if rewritten_uniform && condition != 7 {
                                6 - condition
                            } else {
                                condition
                            };
                            let mask = 1u32 << source;
                            ctx.mov_imm(252, 1);
                            if rewritten_uniform && condition != 7 {
                                ctx.save_predicate(mask);
                                ctx.emit(
                                    0x38f0_0000_0007_0000 | (239u64 << 8) | (u64::from(mask) << 20),
                                );
                            }
                            ctx.emit(
                                0x5ca0_0000_0000_0000
                                    | predicate
                                    | 251
                                    | (252u64 << 8)
                                    | (255u64 << 20)
                                    | (u64::from(source) << 39)
                                    | (u64::from(ctx.insn.bits(90, 1)) << 42),
                            );
                            if rewritten_uniform && condition != 7 {
                                ctx.restore_predicate(mask);
                            }
                            let w =
                                ctx.base(0x5c10_0000_0000_0000) | (250u64 << 8) | (251u64 << 20);
                            ctx.emit(w);
                        }
                    }
                } else {
                    let extended = ctx.insn.bits(74, 1) != 0;
                    let negate_a = ctx.insn.bits(72, 1) != 0;
                    let negate_b = opcode != 0x810 && ctx.insn.bits(63, 1) != 0;
                    let negate_c = ctx.insn.bits(75, 1) != 0;
                    if (extended || ctx.insn.bits(81, 6) != 0x3f)
                        && (ctx.insn.bits(64, 8) != 255
                            || ctx.insn.bits(84, 3) != 7
                            || negate_a
                            || negate_b
                            || negate_c
                            || (extended
                                && (ctx.insn.bits(81, 3) != 7 || ctx.insn.bits(77, 4) != 15)))
                    {
                        let first_output = ctx.insn.bits(81, 3);
                        let second_output = ctx.insn.bits(84, 3);
                        if rewritten_uniform
                            || guarded_uniform
                            || ctx.insn.bits(73, 1) != 0
                            || ctx.insn.bits(76, 1) != 0
                            || (first_output != 7 && first_output == second_output)
                            || (!extended
                                && (ctx.insn.bits(77, 4) != 15 || ctx.insn.bits(87, 4) != 15))
                            || (opcode == 0x210 && (ctx.insn.words[1] & !0x8000_00ffu32) != 0)
                            || (opcode == 0xa10 && ctx.insn.bits(62, 1) != 0)
                            || (opcode == 0xc10 && (ctx.insn.words[1] & !0x8000_003fu32) != 0)
                        {
                            fail_case!("native three-input carry mode");
                        } else {
                            let mut a = ctx.insn.bits(24, 8);
                            let mut b = ctx.operand(1, false);
                            let mut c = ctx.insn.bits(64, 8);
                            let invert =
                                |ctx: &mut LoweringCtx<'_>, source: &mut u32, target: u32| {
                                    ctx.emit(
                                        OP_LOP32I
                                            | predicate
                                            | u64::from(target)
                                            | (u64::from(*source) << 8)
                                            | (0xffff_ffffu64 << 20)
                                            | (2u64 << 53),
                                    );
                                    *source = target;
                                };
                            if negate_a {
                                invert(&mut ctx, &mut a, 250);
                            }
                            if negate_b {
                                invert(&mut ctx, &mut b, 251);
                            }
                            if negate_c {
                                invert(&mut ctx, &mut c, 252);
                            }
                            let accumulate = |ctx: &mut LoweringCtx<'_>, source: u32| {
                                ctx.emit(
                                    0x5c10_0000_0000_0000
                                        | predicate
                                        | 253
                                        | (253u64 << 8)
                                        | (u64::from(source) << 20)
                                        | (1u64 << 47),
                                );
                                ctx.emit(
                                    0x5c10_0000_0000_0000
                                        | predicate
                                        | 254
                                        | (254u64 << 8)
                                        | (255u64 << 20)
                                        | (1u64 << 43),
                                );
                            };
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 253
                                    | (u64::from(a) << 8)
                                    | (u64::from(b) << 20)
                                    | (1u64 << 47),
                            );
                            ctx.emit(
                                0x5c10_0000_0000_0000
                                    | predicate
                                    | 254
                                    | (255u64 << 8)
                                    | (255u64 << 20)
                                    | (1u64 << 43),
                            );
                            accumulate(&mut ctx, c);
                            if extended {
                                for carry in [ctx.insn.bits(87, 4), ctx.insn.bits(77, 4)] {
                                    if carry == 15 {
                                        continue;
                                    }
                                    ctx.mov_imm(250, 1);
                                    if carry != 7 {
                                        ctx.emit(
                                            0x5ca0_0000_0000_0000
                                                | predicate
                                                | 250
                                                | (250u64 << 8)
                                                | (255u64 << 20)
                                                | (u64::from(carry & 7) << 39)
                                                | (u64::from(carry >> 3) << 42),
                                        );
                                    }
                                    accumulate(&mut ctx, 250);
                                }
                            } else {
                                let ones =
                                    u32::from(negate_a) + u32::from(negate_b) + u32::from(negate_c);
                                if ones != 0 {
                                    ctx.mov_imm(250, ones);
                                    accumulate(&mut ctx, 250);
                                }
                            }
                            if ctx.dest != 255 {
                                let w = ctx.base(0x5c98_0000_0000_0000)
                                    | (253u64 << 20)
                                    | (15u64 << 39);
                                ctx.emit(w);
                            }
                            // An output that is also the guard predicate is written last.
                            let guard_first = (native_predicate & 7) != 7
                                && first_output == (native_predicate & 7);
                            let order = if guard_first { [1u32, 0] } else { [0, 1] };
                            for output in order {
                                let target = if output != 0 { second_output } else { first_output };
                                if target == 7 {
                                    continue;
                                }
                                ctx.mov_imm(250, output + 1);
                                ctx.emit(
                                    0x5b60_0000_0000_0000
                                        | predicate
                                        | 7
                                        | (u64::from(target) << 3)
                                        | (254u64 << 8)
                                        | (250u64 << 20)
                                        | (7u64 << 39)
                                        | (6u64 << 49),
                                );
                            }
                        }
                    } else if (opcode == 0xa10 || opcode == 0xc10) && ctx.insn.bits(81, 3) != 7 {
                        if ctx.insn.bits(64, 8) != 255
                            || ctx.insn.bits(73, 4) != 0
                            || ctx.insn.bits(84, 7) != 0x7f
                            || ctx.insn.bits(77, 4) != 15
                            || ctx.insn.bits(63, 1) != 0
                            || ctx.insn.bits(72, 1) != 0
                            || (opcode == 0xc10 && (ctx.insn.words[1] & !0x3fu32) != 0)
                        {
                            fail_case!("native constant add carry mode");
                        } else {
                            let b = ctx.operand(1, false);
                            let w = ctx.base(0x5c10_0000_0000_0000)
                                | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                | (u64::from(b) << 20);
                            ctx.emit(w);
                            ctx.emit(
                                0x5b60_0000_0000_0000
                                    | predicate
                                    | 7
                                    | (u64::from(ctx.insn.bits(81, 3)) << 3)
                                    | (ctx.dest << 8)
                                    | (u64::from(b) << 20)
                                    | (7u64 << 39)
                                    | (1u64 << 49),
                            );
                        }
                    } else if (opcode == 0xa10 || opcode == 0xc10) && ctx.insn.bits(74, 1) != 0 {
                        if (ctx.insn.words[2] & !0x0f80_0000u32) != 0x007f_e4ff
                            || (opcode == 0xc10 && (ctx.insn.words[1] & !0x3fu32) != 0)
                        {
                            fail_case!("native extended constant add mode");
                        } else {
                            let a = ctx.insn.bits(24, 8);
                            let b = ctx.operand(1, false);
                            ctx.mov_imm(250, 1);
                            ctx.emit(
                                0x5ca0_0000_0000_0000
                                    | predicate
                                    | 250
                                    | (250u64 << 8)
                                    | (255u64 << 20)
                                    | (u64::from(ctx.insn.bits(87, 3)) << 39)
                                    | (u64::from(ctx.insn.bits(90, 1)) << 42),
                            );
                            if a != 255 {
                                ctx.emit(
                                    0x5c10_0000_0000_0000
                                        | predicate
                                        | 250
                                        | (u64::from(a) << 8)
                                        | (250u64 << 20),
                                );
                            }
                            let w = ctx.base(0x5c10_0000_0000_0000)
                                | (u64::from(b) << 8)
                                | (250u64 << 20);
                            ctx.emit(w);
                        }
                    } else if ctx.insn.bits(64, 8) != 255
                        && (ctx.insn.bits(73, 4) & !4u32) == 0
                        && ctx.insn.bits(77, 7) == 0x7f
                        && ctx.insn.bits(84, 7) == 0x7f
                    {
                        // Third source, optionally negated (bit 75; 63 and 72 negate b and a).
                        let b = ctx.operand(1, false);
                        ctx.emit(
                            0x5c10_0000_0000_0000
                                | predicate
                                | 250
                                | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                | (u64::from(b) << 20)
                                | (u64::from(negate_b) << 48)
                                | (u64::from(ctx.insn.bits(72, 1)) << 49),
                        );
                        let w = ctx.base(0x5c10_0000_0000_0000)
                            | (250u64 << 8)
                            | (u64::from(ctx.insn.bits(64, 8)) << 20)
                            | (u64::from(ctx.insn.bits(75, 1)) << 48);
                        ctx.emit(w);
                    } else if ctx.insn.bits(64, 8) != 255
                        || ctx.insn.bits(73, 4) != 0
                        || ctx.insn.bits(77, 7) != 0x7f
                        || ctx.insn.bits(84, 7) != 0x7f
                    {
                        fail_case!("native integer carry/third source");
                    } else if opcode == 0xa10 || opcode == 0xc10 {
                        if opcode == 0xc10 && (ctx.insn.words[1] & !0x8000_003fu32) != 0 {
                            fail_case!("native uniform add operand");
                        } else {
                            let b = ctx.operand(1, false);
                            let w = ctx.base(0x5c10_0000_0000_0000)
                                | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                | (u64::from(b) << 20)
                                | (u64::from(ctx.insn.bits(63, 1)) << 48)
                                | (u64::from(ctx.insn.bits(72, 1)) << 49);
                            ctx.emit(w);
                        }
                    } else if opcode == 0x210 {
                        if (ctx.insn.words[1] & !0x8000_00ffu32) != 0 {
                            fail_case!("native integer add register modifiers");
                        } else {
                            let w = ctx.base(0x5c10_0000_0000_0000)
                                | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                | (u64::from(ctx.insn.bits(32, 8)) << 20)
                                | (u64::from(ctx.insn.bits(63, 1)) << 48)
                                | (u64::from(ctx.insn.bits(72, 1)) << 49);
                            ctx.emit(w);
                        }
                    } else {
                        let w = ctx.base(0x1c00_0000_0000_0000)
                            | (u64::from(ctx.insn.bits(24, 8)) << 8)
                            | (u64::from(ctx.insn.words[1]) << 20)
                            | (u64::from(ctx.insn.bits(72, 1)) << 56);
                        ctx.emit(w);
                    }
                }
            }
            0x949 | 0x958 => {
                // Captured BRX / BRXU with absolute native-PC table values.
                let expected_mode = if opcode == 0x958 { 0x0b80_0000u32 } else { 0x0380_0000u32 };
                if ctx.insn.bits(12, 4) != 7 || (ctx.insn.words[2] & !0x3ffffu32) != expected_mode {
                    fail_case!("native computed branch mode");
                } else {
                    let raw = u64::from(ctx.insn.words[1])
                        | (u64::from(ctx.insn.words[2] & 0x3ffff) << 32);
                    let relative = ((raw << 14) as i64) >> 14;
                    if i64::from(index) * 16 + 16 + relative != 0 {
                        fail_case!("native computed branch relative base");
                    } else {
                        let offset =
                            -i64::from(address_of(ctx.result.instructions.len() as u32)) - 8;
                        if offset < -0x80_0000 {
                            fail_case!("native computed branch range");
                        } else {
                            let source = if opcode == 0x958 {
                                ctx.uniform_register(ctx.insn.bits(24, 8))
                            } else {
                                ctx.insn.bits(24, 8)
                            };
                            if source == u32::MAX {
                                fail_case!("native uniform computed branch source");
                            } else {
                                let predicate = ctx.predicate;
                                ctx.emit(
                                    0xe250_0000_0000_000f
                                        | predicate
                                        | (u64::from(source) << 8)
                                        | (((offset as u64) & 0xff_ffff) << 20),
                                );
                                computed_branch = true;
                            }
                        }
                    }
                }
            }
            0x944 => {
                // Verified CALL.REL.NOINC with link register holding the return PC.
                // A predicated NOINC forward transfer can terminate a loop at its reconvergence
                // point without a return-link setup or matching RET.
                if native_predicate != 7
                    && ctx.insn.words[1] == 16
                    && ctx.insn.words[2] == 0x03c0_0000
                    && index_usize + 2 < code.len()
                    && code[index_usize + 1].bits(0, 12) == 0x947
                {
                    relocations.push(Relocation {
                        output_index: ctx.result.instructions.len() as u32,
                        target: i64::from(index) + 2,
                        call: false,
                        output_target: u32::MAX,
                    });
                    let predicate = ctx.predicate;
                    ctx.emit(0xe240_0000_0000_000f | predicate);
                } else {
                    let adjacent = index != 0
                        && (code[index_usize - 1].words[0] & !0x00ff_0000u32) == 0x0000_7802
                        && code[index_usize - 1].bits(16, 8) < 250
                        && code[index_usize - 1].words[1] == (index + 1) * 16
                        && code[index_usize - 1].words[2] == 0xf00;
                    if index == 0
                        || ctx.insn.words[0] != 0x7944
                        || (ctx.insn.words[2] & !0x3ffffu32) != 0x03c0_0000
                        || (!adjacent && !bounded_control)
                    {
                        fail_case!("native call linkage mode");
                    } else {
                        let raw = u64::from(ctx.insn.words[1])
                            | (u64::from(ctx.insn.words[2] & 0x3ffff) << 32);
                        let relative = ((raw << 14) as i64) >> 14;
                        let target = i64::from(index) * 16 + 16 + relative;
                        if target < 0 || target % 16 != 0 {
                            fail_case!("native call destination alignment");
                        } else {
                            let link = if adjacent {
                                code[index_usize - 1].bits(16, 8)
                            } else {
                                bounded_links[index_usize]
                            };
                            let target_idx = (target / 16) as u32;
                            let mut consistent = true;
                            for call in 0..call_targets.len() {
                                if call_targets[call] == target_idx && call_links[call] != link {
                                    consistent = false;
                                    break;
                                }
                            }
                            if !consistent {
                                fail_case!("native inconsistent call linkage");
                            } else {
                                call_targets.push(target_idx);
                                call_links.push(link);
                                relocations.push(Relocation {
                                    output_index: ctx.result.instructions.len() as u32,
                                    target: target / 16,
                                    call: true,
                                    output_target: u32::MAX,
                                });
                                ctx.emit(0xe260_0000_0007_000f);
                            }
                        }
                    }
                }
            }
            0x950 => {
                // Verified RET.REL.NODEC epilogue restoring the call link.
                let return_reg = ctx.insn.bits(24, 8);
                let mut linked = active_link == Some(return_reg);
                if let Some(link) = active_link {
                    let mut prior = index;
                    while !linked && prior > active_entry {
                        prior -= 1;
                        let p = &code[prior as usize];
                        let copies_link = p.bits(16, 8) == return_reg
                            && p.bits(12, 4) == 7
                            && (((p.words[0] & 0xff00_ffff) == 0x0000_7202
                                && p.words[1] == link
                                && p.words[2] == 0xf00)
                                || ((p.words[0] & 0xff00_ffff) == 0xff00_7224
                                    && p.words[1] == 0xff
                                    && p.words[2] == (0x078e_0000 | link)));
                        if copies_link {
                            linked = true;
                        } else if p.bits(16, 8) == return_reg {
                            break;
                        }
                    }
                }
                if !main_exited
                    || !linked
                    || (ctx.insn.words[0] & 0x00ff_ffff) != 0x0000_7950
                    || return_reg >= 249
                    || (ctx.insn.words[2] & !0x3ffffu32) != 0x03c0_0000
                    || !barrier_tokens.is_empty()
                {
                    fail_case!("native return linkage mode");
                } else {
                    let raw = u64::from(ctx.insn.words[1])
                        | (u64::from(ctx.insn.words[2] & 0x3ffff) << 32);
                    let relative = ((raw << 14) as i64) >> 14;
                    if i64::from(index) * 16 + 16 + relative != 0 {
                        fail_case!("native return relative base");
                    } else {
                        ctx.emit(0xe320_0000_0007_000f);
                        let mut complete = !computed_branch && geometry_exit.is_none();
                        for &target in &call_targets {
                            complete &= target <= index;
                        }
                        if complete {
                            early_finish = true;
                        }
                    }
                }
            }
            0x945 => {
                last_reconvergence_target = last_reconvergence_target
                    .max(i64::from(index) * 16 + 16 + i64::from(ctx.insn.words[1] as i32));
            }
            0x941 | 0x942 | 0x948 | 0x348 | 0xf55 | 0xf56 => {
                // BSSY / BSYNC / BREAK / WARPSYNC / convergence-state save/restore are no-ops.
            }
            0x947 => {
                // BRA.
                let mode = ctx.insn.bits(32, 2);
                if (mode <= 1 && ctx.insn.bits(91, 1) != 0)
                    || (mode == 1 && (ctx.insn.bits(82, 5) != 0 || ctx.insn.bits(92, 13) != 0))
                {
                    fail_case!("native branch convergence mode");
                } else if mode != 2 {
                    let mut branch_predicate = ctx.predicate;
                    if ctx.insn.bits(87, 4) != 7 {
                        if ctx.insn.bits(12, 4) != 7 {
                            relocations.push(Relocation {
                                output_index: ctx.result.instructions.len() as u32,
                                target: i64::from(index) + 1,
                                call: false,
                                output_target: u32::MAX,
                            });
                            ctx.emit(
                                0xe240_0000_0000_000f
                                    | (u64::from(ctx.insn.bits(12, 4) ^ 8u32) << 16),
                            );
                        }
                        branch_predicate = u64::from(ctx.insn.bits(87, 4)) << 16;
                    }
                    let raw = u64::from(ctx.insn.words[1] & !3u32)
                        | (u64::from(ctx.insn.words[2] & 0x3ffff) << 32);
                    let relative = ((raw << 14) as i64) >> 14;
                    let target = i64::from(index) * 16 + 16 + relative;
                    if target < 0 || target % 16 != 0 {
                        fail_case!("native branch destination alignment");
                    } else {
                        let self_branch_candidate = target == i64::from(index) * 16
                            && native_predicate == 7
                            && branch_predicate == (7u64 << 16);
                        let no_prior_target_at_or_past = self_branch_candidate
                            && relocations.iter().all(|r| r.target < i64::from(index));
                        relocations.push(Relocation {
                            output_index: ctx.result.instructions.len() as u32,
                            target: target / 16,
                            call: false,
                            output_target: u32::MAX,
                        });
                        ctx.emit(0xe240_0000_0000_000f | branch_predicate);
                        let unreachable_after_predicated_exit = predicated_exit_seen
                            && after_unconditional_backward_branch
                            && no_prior_target_at_or_past
                            && last_reconvergence_target < target;
                        if self_branch_candidate
                            && (computed_branch
                                || ((exit_seen || unreachable_after_predicated_exit)
                                    && last_reconvergence_target <= target
                                    && relocations.iter().all(|r| r.target <= i64::from(index))))
                        {
                            early_finish = true;
                        } else if target < i64::from(index) * 16
                            && native_predicate == 7
                            && branch_predicate == (7u64 << 16)
                        {
                            previous_unconditional_backward_branch = true;
                        }
                    }
                }
            }
            0x34e => {
                let limit = if uses_uniform_bank { high_uniform_base } else { 246u32 };
                if !geometry_stage {
                    fail_case!("unsupported native opcode");
                } else if native_code_address == 0
                    || ctx.insn.bits(24, 8) != 0
                    || ctx.insn.words[1] != 0
                    || ctx.insn.words[2] != 0
                    || (ctx.dest != 255 && (ctx.dest as u32) + 1 >= limit)
                    || native_predicate != 7
                {
                    fail_case!("native program counter load mode");
                } else if ctx.dest != 255 {
                    let address = native_code_address
                        + u64::from(index) * (std::mem::size_of::<Instruction>() as u64);
                    let dest_u32 = ctx.dest as u32;
                    ctx.mov_imm(dest_u32, address as u32);
                    ctx.mov_imm(dest_u32 + 1, (address >> 32) as u32);
                }
            }
            0x923 | 0x927 => {
                // ISBERD / ISBEWR: task and mesh programs' stage buffer.
                if geometry_stage || tessellation_stage != TessellationStage::None {
                    if opcode != 0x923
                        || ctx.insn.words[1] != 0
                        || ctx.insn.words[2] != 0
                        || ctx.insn.bits(24, 8) == 255
                    {
                        fail_case!(if tessellation_stage != TessellationStage::None {
                            "native tessellation stage buffer read mode"
                        } else {
                            "native geometry stage buffer read mode"
                        });
                    } else {
                        let w = ctx.base(0x5c98_0000_0000_0000)
                            | (15u64 << 39)
                            | (u64::from(ctx.insn.bits(24, 8)) << 20);
                        ctx.emit(w);
                    }
                } else {
                    // Lowered as a Maxwell 0xefc0 pseudo instruction for task/mesh stages.
                    let write = opcode == 0x927;
                    let region = ctx.insn.bits(76, 2);
                    let output = ctx.insn.bits(79, 1) != 0;
                    let output_read =
                        !write && output && ctx.insn.bits(75, 1) != 0 && ctx.insn.bits(78, 1) == 0;
                    if (ctx.insn.words[2] & !0xf800u32) != 0
                        || (region != 0 && region != 3)
                        || (write != output && !output_read)
                        || (!write && region != 3)
                        || (!write && ctx.dest == 255)
                    {
                        fail_case!("native stage buffer access mode");
                    } else {
                        let predicate = ctx.predicate;
                        let reg_field =
                            if write { u64::from(ctx.insn.bits(32, 8)) } else { ctx.dest };
                        ctx.emit(
                            0xefc0_0000_0000_0000
                                | predicate
                                | reg_field
                                | (u64::from(ctx.insn.bits(24, 8)) << 8)
                                | (u64::from(ctx.insn.bits(40, 24)) << 20)
                                | (u64::from(ctx.insn.bits(75, 1)) << 44)
                                | (u64::from(region == 3) << 45)
                                | (u64::from(ctx.insn.bits(78, 1)) << 46)
                                | (u64::from(output) << 47)
                                | (u64::from(write) << 48),
                        );
                    }
                }
            }
            0x94d => {
                // EXIT.
                let handler_opt = geometry_exit.as_ref().and_then(|env| {
                    if index * (std::mem::size_of::<Instruction>() as u32) < env.handler {
                        Some((env.handler, env.has_returns))
                    } else {
                        None
                    }
                });
                if let Some((handler, has_returns)) = handler_opt {
                    let handler_idx =
                        i64::from(handler / (std::mem::size_of::<Instruction>() as u32));
                    relocations.push(Relocation {
                        output_index: ctx.result.instructions.len() as u32,
                        target: handler_idx,
                        call: false,
                        output_target: u32::MAX,
                    });
                    let predicate = ctx.predicate;
                    ctx.emit(0xe240_0000_0000_000f | predicate);
                    let pending_main_branch = relocations.iter().any(|relocation| {
                        !relocation.call
                            && relocation.target > i64::from(index)
                            && relocation.target != handler_idx
                    });
                    if has_returns
                        && native_predicate == 7
                        && !main_exited
                        && !pending_main_branch
                        && !call_targets.is_empty()
                    {
                        let mut overlaps = false;
                        for &target in &call_targets {
                            if target <= index {
                                overlaps = true;
                                break;
                            }
                        }
                        if overlaps {
                            fail_case!("native call target overlaps main program");
                        } else {
                            main_exited = true;
                        }
                    }
                } else if ctx.insn.bits(84, 2) != 0 {
                    fail_case!("native conditional/special EXIT");
                } else if ctx.insn.bits(87, 4) != 7 {
                    predicated_exit_seen = true;
                    // @Pg EXIT Pc: exits when both hold; skip over Pc-predicated EXIT unless Pg.
                    if native_predicate != 7 {
                        relocations.push(Relocation {
                            output_index: ctx.result.instructions.len() as u32,
                            target: i64::from(index) + 1,
                            call: false,
                            output_target: u32::MAX,
                        });
                        ctx.emit(
                            0xe240_0000_0000_000f | (u64::from(native_predicate ^ 8u32) << 16),
                        );
                    }
                    ctx.emit(0xe300_0000_0000_000f | (u64::from(ctx.insn.bits(87, 4)) << 16));
                } else {
                    let predicate = ctx.predicate;
                    ctx.emit(0xe300_0000_0000_000f | predicate);
                    if ctx.insn.bits(12, 4) != 7 {
                        predicated_exit_seen = true;
                    } else {
                        exit_seen = true;
                        if !barrier_tokens.is_empty() {
                            fail_case!("native unclosed reconvergence scope");
                        } else if call_targets.is_empty() {
                            let pending_branch =
                                relocations.iter().any(|r| r.target > i64::from(index));
                            if !pending_branch && !computed_branch {
                                early_finish = true;
                            }
                        } else {
                            let pending_main_branch =
                                relocations.iter().any(|r| !r.call && r.target > i64::from(index));
                            if !main_exited && pending_main_branch {
                                // Main program continues past this path's EXIT.
                            } else if main_exited {
                                let mut complete =
                                    relocations.iter().all(|r| r.target <= i64::from(index));
                                for &target in &call_targets {
                                    complete &= target <= index;
                                }
                                if complete && !computed_branch {
                                    early_finish = true;
                                }
                            } else {
                                let mut overlaps = false;
                                for &target in &call_targets {
                                    if target <= index {
                                        overlaps = true;
                                        break;
                                    }
                                }
                                if overlaps {
                                    fail_case!("native call target overlaps main program");
                                } else {
                                    let pending_branch = relocations.iter().any(|r| {
                                        r.target > i64::from(index)
                                            && !call_targets.contains(&(r.target as u32))
                                    });
                                    if !pending_branch {
                                        main_exited = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                fail_case!("unsupported native opcode");
            }
        }

        if let Some(reason) = case_error {
            return fail_program(result, index, reason);
        }
        if early_finish {
            return finish_program(result, &relocations, index);
        }
        let op_err = ctx.operand_error;
        if !op_err.is_empty() {
            return fail_program(result, index, op_err);
        }
        if output_mask != 0 {
            ctx.emit(0x38e8_0000_0007_0000 | 239 | (239u64 << 8) | (u64::from(output_mask) << 20));
            ctx.emit(0x38f0_0000_0007_0000 | (254u64 << 8) | (u64::from(output_mask) << 20));
        }
        if guarded_uniform {
            ctx.restore_predicate(guard_mask);
        }
        if !pressure.suffix.is_empty() {
            // Branches that skip the rest of this instruction land on its copies back.
            let suffix_start = result.instructions.len() as u32;
            for pending in &mut relocations[relocation_start..] {
                if !pending.call
                    && (pending.output_index as usize) >= instruction_start
                    && pending.target == i64::from(index) + 1
                {
                    pending.output_target = suffix_start;
                }
            }
            result.instructions.extend_from_slice(&pressure.suffix);
        }
    }

    fail_program(
        result,
        code.len() as u32,
        if main_exited {
            "native program lacks captured library return"
        } else {
            "native program has no unconditional EXIT"
        },
    )
}

/// Lowers native Ampere instructions to canonical Maxwell instructions, automatically retrying
/// with additional high-uniform mirror slots when `UR28+` registers are referenced.
pub fn lower_to_maxwell(code: &[Instruction], options: LoweringOptions<'_>) -> LoweredProgram {
    let mut high_uniforms = 0u32;
    loop {
        let lowered = lower_to_maxwell_with(code, high_uniforms, options);
        if lowered.is_ok() || lowered.high_uniform_registers <= high_uniforms {
            return lowered;
        }
        high_uniforms = lowered.high_uniform_registers;
    }
}
