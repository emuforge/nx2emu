//! Minimal AArch64 instruction encoder for passthrough JIT code generation.

/// Host register assignments inside generated code.
pub const TMP0: u32 = 16;
pub const TMP1: u32 = 17;
pub const TMP2: u32 = 24;
pub const REG_BUDGET: u32 = 25;
pub const REG_TABLE: u32 = 26;
pub const REG_CTX: u32 = 27;
pub const REG_VIEW: u32 = 28;
pub const XZR: u32 = 31;
pub const SP: u32 = 31;

/// Returns true if guest general-purpose register `reg` (`0..=30`) is kept 1:1 in a host register.
#[inline]
pub const fn is_resident(reg: u32) -> bool {
    matches!(reg, 0..=15 | 19..=23)
}

/// Instruction buffer emitting little-endian 32-bit AArch64 words.
#[derive(Default)]
pub struct Encoder {
    words: Vec<u32>,
}

impl Encoder {
    pub fn new() -> Self {
        Self { words: Vec::with_capacity(128) }
    }

    pub fn pos(&self) -> usize {
        self.words.len()
    }

    pub fn byte_len(&self) -> usize {
        self.words.len() * 4
    }

    pub fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    pub fn patch(&mut self, index: usize, word: u32) {
        self.words[index] = word;
    }

    pub fn into_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for word in self.words {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out
    }

    pub fn ret(&mut self) {
        self.emit(0xd65f_03c0);
    }

    pub fn br(&mut self, rn: u32) {
        debug_assert!(rn < 32);
        self.emit(0xd61f_0000 | (rn << 5));
    }

    pub fn dmb_ish(&mut self) {
        self.emit(0xd503_3bbf);
    }

    /// `ORR Xd, XZR, Xm` (64-bit register move; does not affect flags).
    pub fn mov_reg(&mut self, rd: u32, rm: u32) {
        if rd != rm {
            self.emit(0xaa00_03e0 | (rm << 16) | rd);
        }
    }

    /// `ADD Xd, SP, #0` (copy host SP into GPR).
    pub fn mov_from_sp(&mut self, rd: u32) {
        self.emit(0x9100_03e0 | rd);
    }

    pub fn movz(&mut self, rd: u32, imm16: u16, hw: u32) {
        debug_assert!(hw < 4);
        self.emit(0xd280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd);
    }

    pub fn movn(&mut self, rd: u32, imm16: u16, hw: u32) {
        debug_assert!(hw < 4);
        self.emit(0x9280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd);
    }

    pub fn movk(&mut self, rd: u32, imm16: u16, hw: u32) {
        debug_assert!(hw < 4);
        self.emit(0xf280_0000 | (hw << 21) | (u32::from(imm16) << 5) | rd);
    }

    /// Materializes an arbitrary 64-bit constant into `rd` without modifying `NZCV`.
    pub fn mov_imm64(&mut self, rd: u32, value: u64) {
        if value == 0 {
            self.movz(rd, 0, 0);
            return;
        }
        let inv = !value;
        if inv <= 0xffff {
            self.movn(rd, inv as u16, 0);
            return;
        }
        let mut first = true;
        for hw in 0..4_u32 {
            let chunk = (value >> (hw * 16)) as u16;
            if chunk != 0 {
                if first {
                    self.movz(rd, chunk, hw);
                    first = false;
                } else {
                    self.movk(rd, chunk, hw);
                }
            }
        }
    }

    /// `ADD Xd, Xn, #imm12` (or shifted by 12). Note: `rn=31`/`rd=31` mean SP.
    pub fn add_imm(&mut self, rd: u32, rn: u32, imm12: u32, shift12: bool) {
        debug_assert!(imm12 < 4096);
        self.emit(0x9100_0000 | (u32::from(shift12) << 22) | (imm12 << 10) | (rn << 5) | rd);
    }

    /// `SUB Xd, Xn, #imm12` (or shifted by 12). Note: `rn=31`/`rd=31` mean SP.
    pub fn sub_imm(&mut self, rd: u32, rn: u32, imm12: u32, shift12: bool) {
        debug_assert!(imm12 < 4096);
        self.emit(0xd100_0000 | (u32::from(shift12) << 22) | (imm12 << 10) | (rn << 5) | rd);
    }

    /// Adds a small signed constant (`-0xfff_000..=0xfff_fff`) without modifying `NZCV`.
    pub fn add_signed_imm(&mut self, rd: u32, rn: u32, delta: i64) {
        if delta == 0 {
            self.mov_reg(rd, rn);
            return;
        }
        if delta > 0 {
            let u = delta as u64;
            let lo = (u & 0xfff) as u32;
            let hi = ((u >> 12) & 0xfff) as u32;
            if hi == 0 {
                self.add_imm(rd, rn, lo, false);
            } else if lo == 0 {
                self.add_imm(rd, rn, hi, true);
            } else {
                self.add_imm(rd, rn, hi, true);
                self.add_imm(rd, rd, lo, false);
            }
        } else {
            let u = delta.unsigned_abs();
            let lo = (u & 0xfff) as u32;
            let hi = ((u >> 12) & 0xfff) as u32;
            if hi == 0 {
                self.sub_imm(rd, rn, lo, false);
            } else if lo == 0 {
                self.sub_imm(rd, rn, hi, true);
            } else {
                self.sub_imm(rd, rn, hi, true);
                self.sub_imm(rd, rd, lo, false);
            }
        }
    }

    /// `ADD Xd, Xn, Xm, LSL #shift`.
    pub fn add_reg_lsl(&mut self, rd: u32, rn: u32, rm: u32, shift: u32) {
        debug_assert!(shift < 64);
        self.emit(0x8b00_0000 | (rm << 16) | (shift << 10) | (rn << 5) | rd);
    }

    /// `ADD Xd, Xn, Xm, <option> #shift`.
    pub fn add_ext(&mut self, rd: u32, rn: u32, rm: u32, option: u32, shift: u32) {
        debug_assert!(option < 8 && shift <= 4);
        self.emit(0x8b20_0000 | (rm << 16) | (option << 13) | (shift << 10) | (rn << 5) | rd);
    }

    /// `EOR Xd, Xn, Xm` (does not modify flags).
    pub fn eor_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xca00_0000 | (rm << 16) | (rn << 5) | rd);
    }

    /// `ORR Wd, Wn, Wm` (32-bit OR).
    pub fn orr_reg32(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0x2a00_0000 | (rm << 16) | (rn << 5) | rd);
    }

    /// `AND Xd, Xn, #0x00ff_ffff_ffff_ffff` (strips TBI0 top byte without touching flags).
    pub fn and_tbi_mask(&mut self, rd: u32, rn: u32) {
        self.emit(0x9240_dc00 | (rn << 5) | rd);
    }

    /// `AND Xd, Xn, #0xf000_0000` (masks NZCV bits without touching flags).
    pub fn and_nzcv_mask(&mut self, rd: u32, rn: u32) {
        self.emit(0x9264_0c00 | (rn << 5) | rd);
    }

    /// `AND Xd, Xn, #((1 << bits) - 1)` for `1 <= bits <= 63`.
    pub fn and_low_mask(&mut self, rd: u32, rn: u32, bits: u32) {
        debug_assert!((1..=63).contains(&bits));
        self.emit(0x9240_0000 | ((bits - 1) << 10) | (rn << 5) | rd);
    }

    /// `LSR Xd, Xn, #shift` (`UBFM Xd, Xn, #shift, #63`, does not modify flags).
    pub fn lsr_imm(&mut self, rd: u32, rn: u32, shift: u32) {
        debug_assert!((1..=63).contains(&shift));
        self.emit(0xd340_fc00 | (shift << 16) | (rn << 5) | rd);
    }

    /// `UBFX Xd, Xn, #lsb, #width` (does not modify flags).
    pub fn ubfx(&mut self, rd: u32, rn: u32, lsb: u32, width: u32) {
        debug_assert!(width >= 1 && lsb + width <= 64);
        self.emit(0xd340_0000 | (lsb << 16) | ((lsb + width - 1) << 10) | (rn << 5) | rd);
    }

    /// `LDR Xt, [Xn, #byte_off]` (unsigned offset, multiple of 8).
    pub fn ldr_u64(&mut self, rt: u32, rn: u32, byte_off: usize) {
        debug_assert!(byte_off.is_multiple_of(8) && byte_off / 8 < 4096);
        self.emit(0xf940_0000 | (((byte_off / 8) as u32) << 10) | (rn << 5) | rt);
    }

    /// `STR Xt, [Xn, #byte_off]` (unsigned offset, multiple of 8).
    pub fn str_u64(&mut self, rt: u32, rn: u32, byte_off: usize) {
        debug_assert!(byte_off.is_multiple_of(8) && byte_off / 8 < 4096);
        self.emit(0xf900_0000 | (((byte_off / 8) as u32) << 10) | (rn << 5) | rt);
    }

    /// `LDR Wt, [Xn, #byte_off]` (unsigned offset, multiple of 4).
    pub fn ldr_u32(&mut self, rt: u32, rn: u32, byte_off: usize) {
        debug_assert!(byte_off.is_multiple_of(4) && byte_off / 4 < 4096);
        self.emit(0xb940_0000 | (((byte_off / 4) as u32) << 10) | (rn << 5) | rt);
    }

    /// `STR Wt, [Xn, #byte_off]` (unsigned offset, multiple of 4).
    pub fn str_u32(&mut self, rt: u32, rn: u32, byte_off: usize) {
        debug_assert!(byte_off.is_multiple_of(4) && byte_off / 4 < 4096);
        self.emit(0xb900_0000 | (((byte_off / 4) as u32) << 10) | (rn << 5) | rt);
    }

    /// `STRB Wt, [Xn, #byte_off]` (unsigned byte offset).
    pub fn strb_u8(&mut self, rt: u32, rn: u32, byte_off: usize) {
        debug_assert!(byte_off < 4096);
        self.emit(0x3900_0000 | ((byte_off as u32) << 10) | (rn << 5) | rt);
    }

    /// `LDUR Xt, [Xn, #imm9]` (signed byte offset `-256..=255`).
    #[cfg(target_os = "macos")]
    pub fn ldur_u64(&mut self, rt: u32, rn: u32, imm9: i32) {
        debug_assert!((-256..=255).contains(&imm9));
        self.emit(0xf840_0000 | (((imm9 as u32) & 0x1ff) << 12) | (rn << 5) | rt);
    }

    /// `LDR Xt, [Xn, Xm, LSL #3]` (64-bit scaled register-offset load).
    #[cfg(target_os = "macos")]
    pub fn ldr_u64_reg_lsl3(&mut self, rt: u32, rn: u32, rm: u32) {
        self.emit(0xf860_7800 | (rm << 16) | (rn << 5) | rt);
    }

    /// `BFI Xd, Xn, #0, #12` (`BFM Xd, Xn, #0, #11`): inserts low 12 bits of `Xn` into `Xd`.
    #[cfg(target_os = "macos")]
    pub fn bfi_low12(&mut self, rd: u32, rn: u32) {
        self.emit(0xb340_2c00 | (rn << 5) | rd);
    }

    /// `STUR Xt, [Xn, #imm9]` (signed byte offset `-256..=255`).
    pub fn stur_u64(&mut self, rt: u32, rn: u32, imm9: i32) {
        debug_assert!((-256..=255).contains(&imm9));
        self.emit(0xf800_0000 | (((imm9 as u32) & 0x1ff) << 12) | (rn << 5) | rt);
    }

    /// `STP Xt1, Xt2, [Xn, #imm_bytes]!` (pre-index).
    pub fn stp_x_pre(&mut self, rt1: u32, rt2: u32, rn: u32, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0 && (-512..=504).contains(&imm_bytes));
        self.emit(
            0xa980_0000 | ((((imm_bytes / 8) as u32) & 0x7f) << 15) | (rt2 << 10) | (rn << 5) | rt1,
        );
    }

    /// `LDP Xt1, Xt2, [Xn], #imm_bytes` (post-index).
    pub fn ldp_x_post(&mut self, rt1: u32, rt2: u32, rn: u32, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0 && (-512..=504).contains(&imm_bytes));
        self.emit(
            0xa8c0_0000 | ((((imm_bytes / 8) as u32) & 0x7f) << 15) | (rt2 << 10) | (rn << 5) | rt1,
        );
    }

    /// `STP Xt1, Xt2, [Xn, #imm_bytes]`.
    pub fn stp_x(&mut self, rt1: u32, rt2: u32, rn: u32, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0 && (-512..=504).contains(&imm_bytes));
        self.emit(
            0xa900_0000 | ((((imm_bytes / 8) as u32) & 0x7f) << 15) | (rt2 << 10) | (rn << 5) | rt1,
        );
    }

    /// `LDP Xt1, Xt2, [Xn, #imm_bytes]`.
    pub fn ldp_x(&mut self, rt1: u32, rt2: u32, rn: u32, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0 && (-512..=504).contains(&imm_bytes));
        self.emit(
            0xa940_0000 | ((((imm_bytes / 8) as u32) & 0x7f) << 15) | (rt2 << 10) | (rn << 5) | rt1,
        );
    }

    /// `STP Dt1, Dt2, [Xn, #imm_bytes]`.
    pub fn stp_d(&mut self, dt1: u32, dt2: u32, rn: u32, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0 && (-512..=504).contains(&imm_bytes));
        self.emit(
            0x6d00_0000 | ((((imm_bytes / 8) as u32) & 0x7f) << 15) | (dt2 << 10) | (rn << 5) | dt1,
        );
    }

    /// `LDP Dt1, Dt2, [Xn, #imm_bytes]`.
    pub fn ldp_d(&mut self, dt1: u32, dt2: u32, rn: u32, imm_bytes: i32) {
        debug_assert!(imm_bytes % 8 == 0 && (-512..=504).contains(&imm_bytes));
        self.emit(
            0x6d40_0000 | ((((imm_bytes / 8) as u32) & 0x7f) << 15) | (dt2 << 10) | (rn << 5) | dt1,
        );
    }

    /// `STP Qt1, Qt2, [Xn, #imm_bytes]`.
    pub fn stp_q(&mut self, qt1: u32, qt2: u32, rn: u32, imm_bytes: i32) {
        debug_assert!(imm_bytes % 16 == 0 && (-1024..=1008).contains(&imm_bytes));
        self.emit(
            0xad00_0000
                | ((((imm_bytes / 16) as u32) & 0x7f) << 15)
                | (qt2 << 10)
                | (rn << 5)
                | qt1,
        );
    }

    /// `LDP Qt1, Qt2, [Xn, #imm_bytes]`.
    pub fn ldp_q(&mut self, qt1: u32, qt2: u32, rn: u32, imm_bytes: i32) {
        debug_assert!(imm_bytes % 16 == 0 && (-1024..=1008).contains(&imm_bytes));
        self.emit(
            0xad40_0000
                | ((((imm_bytes / 16) as u32) & 0x7f) << 15)
                | (qt2 << 10)
                | (rn << 5)
                | qt1,
        );
    }

    /// Encodes `B #word_delta` (signed 26-bit instruction offset, +/-128 MiB).
    pub const fn encode_b(word_delta: i32) -> u32 {
        assert!(
            word_delta >= -(1 << 25) && word_delta < (1 << 25),
            "ARM64 B target out of +/-128 MiB range"
        );
        0x1400_0000 | ((word_delta as u32) & 0x03ff_ffff)
    }

    pub fn b(&mut self, word_delta: i32) {
        self.emit(Self::encode_b(word_delta));
    }

    pub fn b_cond(&mut self, cond: u32, word_delta: i32) {
        debug_assert!(cond < 16 && (-(1 << 18)..(1 << 18)).contains(&word_delta));
        self.emit(0x5400_0000 | (((word_delta as u32) & 0x7_ffff) << 5) | (cond & 0xf));
    }

    pub fn cbz(&mut self, wide: bool, rt: u32, word_delta: i32) {
        debug_assert!((-(1 << 18)..(1 << 18)).contains(&word_delta));
        self.emit(
            (u32::from(wide) << 31) | 0x3400_0000 | (((word_delta as u32) & 0x7_ffff) << 5) | rt,
        );
    }

    pub fn cbnz(&mut self, wide: bool, rt: u32, word_delta: i32) {
        debug_assert!((-(1 << 18)..(1 << 18)).contains(&word_delta));
        self.emit(
            (u32::from(wide) << 31) | 0x3500_0000 | (((word_delta as u32) & 0x7_ffff) << 5) | rt,
        );
    }

    pub fn tbz(&mut self, rt: u32, bit: u32, word_delta: i32) {
        debug_assert!(bit < 64 && (-(1 << 13)..(1 << 13)).contains(&word_delta));
        self.emit(
            0x3600_0000
                | ((bit >> 5) << 31)
                | ((bit & 0x1f) << 19)
                | (((word_delta as u32) & 0x3fff) << 5)
                | rt,
        );
    }

    pub fn tbnz(&mut self, rt: u32, bit: u32, word_delta: i32) {
        debug_assert!(bit < 64 && (-(1 << 13)..(1 << 13)).contains(&word_delta));
        self.emit(
            0x3700_0000
                | ((bit >> 5) << 31)
                | ((bit & 0x1f) << 19)
                | (((word_delta as u32) & 0x3fff) << 5)
                | rt,
        );
    }

    pub fn mrs_nzcv(&mut self, rt: u32) {
        self.emit(0xd53b_4200 | rt);
    }

    pub fn msr_nzcv(&mut self, rt: u32) {
        self.emit(0xd51b_4200 | rt);
    }

    pub fn mrs_fpcr(&mut self, rt: u32) {
        self.emit(0xd53b_4400 | rt);
    }

    pub fn msr_fpcr(&mut self, rt: u32) {
        self.emit(0xd51b_4400 | rt);
    }

    pub fn mrs_fpsr(&mut self, rt: u32) {
        self.emit(0xd53b_4420 | rt);
    }

    pub fn msr_fpsr(&mut self, rt: u32) {
        self.emit(0xd51b_4420 | rt);
    }
}
