//! Lanes of integers, moves of lanes, and the loads and stores of several registers.
//!
//! As in [`super::vector`], V registers stay in the context, and XMM0 to XMM3 are only used inside of an instruction.

use nx2_cpu::Op;

use super::{Address, Block, RAX, RCX, RDX, RSP, Reg, bit, bits};

/// The host's shifts of lanes by a number.
const RIGHT: u8 = 2;
const LEFT: u8 = 6;

/// Which of these instructions are translated.
pub fn can(op: Op, word: u32) -> bool {
    match op {
        Op::AddSub
        | Op::Cmgt
        | Op::Cmge
        | Op::CmtstCmeq
        | Op::CmgtCmgeZero
        | Op::CmeqCmleZero
        | Op::CmltZero
        | Op::AbsNeg
        | Op::Not
        | Op::Cnt
        | Op::Rev64
        | Op::Rev32Vector
        | Op::Rev16Vector
        | Op::AddpScalar
        | Op::Xtn
        | Op::Shll
        | Op::Uzp
        | Op::Trn
        | Op::Zip
        | Op::Ext
        | Op::MaxInt
        | Op::MinInt
        | Op::Abd
        | Op::Aba
        | Op::ShrImm
        | Op::SraImm
        | Op::RshrImm
        | Op::RsraImm
        | Op::Sri
        | Op::ShlSli
        | Op::Shll2
        | Op::Shrn
        | Op::QshlImm
        | Op::Qshlu
        | Op::Qshrn
        | Op::Qshrun
        | Op::AddSubLong
        | Op::AddSubWide
        | Op::Mull
        | Op::MlalMlsl
        | Op::MullElement
        | Op::MlalMlslElement
        | Op::MulElement
        | Op::MlaMlsElement
        | Op::DupGeneral
        | Op::DupElement
        | Op::Smov
        | Op::Table
        | Op::Hadd
        | Op::Rhadd
        | Op::Hsub
        | Op::AddLongPair
        | Op::AdalpPair
        | Op::MaxPair
        | Op::MinPair
        | Op::MaxAcross
        | Op::MinAcross
        | Op::Logic
        | Op::Mul
        | Op::Pmul
        | Op::MlaMls
        | Op::AddPair
        | Op::AddAcross
        | Op::AddLongAcross
        | Op::Dot
        | Op::DotElement
        | Op::AbalAbdl
        | Op::AddSubHighNarrow
        | Op::RbitVector
        | Op::ClsClz
        | Op::Pmull
        | Op::Qadd
        | Op::Qsub
        | Op::QaddOther
        | Op::QabsQneg
        | Op::Qxtn
        | Op::Qxtun
        | Op::Qdmulh
        | Op::QdmulhElement
        | Op::Qrdmlah
        | Op::QrdmlahElement
        | Op::Qdmull
        | Op::QdmullElement
        | Op::Qdmlal
        | Op::QdmlalElement
        | Op::Shl
        | Op::Rshl
        | Op::Qshl
        | Op::Qrshl => true,
        // LD1 to LD4 and ST1 to ST4. Arm has no lanes of 64 bits in half a register.
        Op::Structures => match bits(word, 12, 4) {
            0b0000 | 0b0100 | 0b1000 => bits(word, 10, 2) != 3 || bit(word, 30),
            kind => kind & 2 == 2,
        },
        Op::StructureElement => true,
        _ => false,
    }
}

/// Bytes of an instruction that has several registers, for all of them together.
pub fn structure_size(op: Op, word: u32) -> u32 {
    if op == Op::Structures {
        let registers = match bits(word, 12, 4) {
            0b0000 | 0b0010 => 4,
            0b0100 | 0b0110 => 3,
            0b0111 => 1,
            _ => 2,
        };
        return registers * if bit(word, 30) { 16 } else { 8 };
    }
    let registers = (bits(word, 13, 1) << 1 | bits(word, 21, 1)) + 1;
    registers << element_scale(word)
}

/// The size of an element of LD1 to LD4, as a power of two.
fn element_scale(word: u32) -> u32 {
    match bits(word, 14, 2) {
        2 if bit(word, 10) => 3,
        3 => bits(word, 10, 2),
        kind => kind,
    }
}

/// A mask for PSHUFB, which takes byte `of(n)` for byte n, or a zero.
fn shuffle(of: impl Fn(u32) -> Option<u32>) -> (u64, u64) {
    let half = |start| {
        (0..8).fold(0, |all, n: u32| all | u64::from(of(start + n).unwrap_or(0x80)) << (8 * n))
    };
    (half(0), half(8))
}

impl Block {
    /// An instruction of SSE2 for packed integers.
    fn packed(&mut self, opcode: u8, to: Reg, from: Reg) {
        self.code.extend([0x66, 0x0f, opcode, 0xc0 | to << 3 | from]);
    }

    /// A later one.
    fn packed_more(&mut self, opcode: u8, to: Reg, from: Reg) {
        self.code.extend([0x66, 0x0f, 0x38, opcode, 0xc0 | to << 3 | from]);
    }

    /// One whose lanes have the size 1 << `scale`, with the opcodes in this order.
    fn lanes(&mut self, opcodes: [u8; 4], scale: u32, to: Reg, from: Reg) {
        self.packed(opcodes[scale as usize], to, from);
    }

    fn add_lanes(&mut self, scale: u32, to: Reg, from: Reg) {
        self.lanes([0xfc, 0xfd, 0xfe, 0xd4], scale, to, from);
    }

    fn subtract_lanes(&mut self, scale: u32, to: Reg, from: Reg) {
        self.lanes([0xf8, 0xf9, 0xfa, 0xfb], scale, to, from);
    }

    /// Ones in each lane of `to` that is larger, both signed.
    fn greater(&mut self, scale: u32, to: Reg, from: Reg) {
        if scale == 3 {
            self.packed_more(0x37, to, from);
        } else {
            self.lanes([0x64, 0x65, 0x66, 0], scale, to, from);
        }
    }

    fn equal(&mut self, scale: u32, to: Reg, from: Reg) {
        if scale == 3 {
            self.packed_more(0x29, to, from);
        } else {
            self.lanes([0x74, 0x75, 0x76, 0], scale, to, from);
        }
    }

    fn copy(&mut self, to: Reg, from: Reg) {
        self.packed(0x6f, to, from);
    }

    pub(super) fn zeros(&mut self, to: Reg) {
        self.packed(0xef, to, to);
    }

    /// NOT. Changes XMM3.
    fn invert(&mut self, to: Reg) {
        self.packed(0x76, 3, 3);
        self.packed(0xef, to, 3);
    }

    /// Changes RAX and XMM3.
    fn constant(&mut self, to: Reg, (low, high): (u64, u64)) {
        self.number(RAX, low);
        self.xmm_from(to, RAX);
        if low == high {
            self.packed(0x6c, to, to);
        } else {
            self.number(RAX, high);
            self.xmm_from(3, RAX);
            self.packed(0x6c, to, 3);
        }
    }

    /// Changes RAX, XMM2 and XMM3.
    fn shuffled(&mut self, to: Reg, mask: (u64, u64)) {
        self.constant(2, mask);
        self.packed_more(0, to, 2);
    }

    /// Clears what is above the first `size` bytes (1, 2, 4, 8 or 16). Changes RAX for < 8 bytes.
    fn zero_above(&mut self, size: u32, reg: Reg) {
        match size {
            1 => {
                self.sse(0x66, false, 0x0f7e, reg, RAX);
                self.opcode_byte(false, 0x0fb6, RAX, RAX);
                self.sse(0x66, false, 0x0f6e, reg, RAX);
            }
            2 => {
                self.sse(0x66, false, 0x0f7e, reg, RAX);
                self.rr(false, 0x0fb7, RAX, RAX);
                self.sse(0x66, false, 0x0f6e, reg, RAX);
            }
            _ => self.only(size, reg),
        }
    }

    /// Loads the low `bytes` (1, 2, 4, 8 or 16) of `Vn` into `to` with zeros above them.
    fn get_active(&mut self, to: Reg, n: u32, bytes: u32) {
        self.get(to, n, 0, bytes.max(4));
        if bytes < 4 {
            self.zero_above(bytes, to);
        }
    }

    /// Saturating add (`!sub`) or sub (`sub`) of `xmm0` and `xmm1` across `scale` lanes (`0..=3`),
    /// updating `FPSR.QC`. Inactive upper lanes must be zero in both inputs.
    /// Clobbers `xmm1..3`, `RAX`, `RCX`, and host flags.
    fn sat_add_sub_lanes(&mut self, scale: u32, unsigned: bool, sub: bool) {
        self.copy(2, 0);
        if sub {
            self.subtract_lanes(scale, 2, 1);
        } else {
            self.add_lanes(scale, 2, 1);
        }
        match (scale, unsigned) {
            (0 | 1, _) => {
                let opcodes =
                    if sub { [[0xe8, 0xe9], [0xd8, 0xd9]] } else { [[0xec, 0xed], [0xdc, 0xdd]] };
                self.packed(opcodes[usize::from(unsigned)][scale as usize], 0, 1);
            }
            (2, true) => {
                if sub {
                    // max_u(a, b) - b saturates at 0.
                    self.packed_more(0x3f, 0, 1); // PMAXUD
                    self.subtract_lanes(2, 0, 1);
                } else {
                    // Overflow iff max_u(a + b, a) != a + b.
                    self.copy(1, 2);
                    self.packed_more(0x3f, 1, 0); // PMAXUD
                    self.equal(2, 1, 2);
                    self.invert(1);
                    self.copy(0, 2);
                    self.packed(0xeb, 0, 1);
                }
            }
            (2, false) => {
                // Signed 32-bit saturating add/sub.
                self.copy(3, 0);
                self.packed(0xef, 3, 2);
                if sub {
                    self.packed(0xef, 1, 0);
                } else {
                    self.packed(0xef, 1, 2);
                }
                self.packed(0xdb, 1, 3);
                self.shift_lanes(2, 4, 1, 31);
                self.shift_lanes(2, 4, 0, 31);
                self.packed(0x76, 3, 3);
                self.shift_lanes(2, RIGHT, 3, 1);
                self.packed(0xef, 0, 3);
                self.packed(0xdb, 0, 1);
                self.copy(3, 1);
                self.packed(0xdf, 3, 2); // PANDN
                self.packed(0xeb, 0, 3);
            }
            (_, true) => {
                let sign = 1_u64 << 63;
                self.constant(3, (sign, sign));
                self.packed(0xef, 0, 3); // a ^ sign
                if sub {
                    self.packed(0xef, 1, 3); // b ^ sign
                    self.greater(3, 1, 0); // (b^s) > (a^s) iff a <u b
                    self.packed(0xdf, 1, 2); // ~underflow & diff
                    self.copy(0, 1);
                } else {
                    self.copy(1, 2);
                    self.packed(0xef, 1, 3); // sum ^ sign
                    self.greater(3, 0, 1); // (a^s) > (sum^s) iff sum <u a
                    self.packed(0xeb, 0, 2); // overflow ? u64::MAX : sum
                }
            }
            (_, false) => {
                // Signed 64-bit saturating add/sub.
                self.copy(3, 0);
                self.packed(0xef, 3, 2); // a ^ res
                if sub {
                    self.packed(0xef, 1, 0); // a ^ b
                } else {
                    self.packed(0xef, 1, 2); // b ^ res
                }
                self.packed(0xdb, 1, 3); // overflow iff bit 63 set
                self.zeros(3);
                self.greater(3, 3, 1); // xmm3 = overflow mask (all-1s iff < 0)
                self.zeros(1);
                self.greater(3, 1, 0); // xmm1 = sign mask of a (all-1s iff a < 0)
                let max = i64::MAX as u64;
                // Set xmm0 = max ^ xmm1 without clobbering xmm3 (`constant` clobbers xmm3 only
                // when low != high; here low == high so xmm3 is preserved).
                self.constant(0, (max, max));
                self.packed(0xef, 0, 1); // 0x7fff..f if a >= 0, 0x8000..0 if a < 0
                self.packed(0xdb, 0, 3);
                self.packed(0xdf, 3, 2); // ~overflow & res
                self.packed(0xeb, 0, 3);
            }
        }
        self.saturated(2, 0);
    }

    /// Saturates two signed `i64` lanes in `xmm0` to `[-2^31, 2^31 - 1]`, updates `FPSR.QC`,
    /// and packs the two resulting `i32` lanes into the low 64 bits of `xmm0`.
    /// Clobbers `xmm1..3`, `RAX`, `RCX`, and host flags.
    fn saturate_i64_to_i32(&mut self) {
        self.copy(2, 0);
        // Clamp > i32::MAX.
        self.constant(1, (0x7fff_ffff, 0x7fff_ffff));
        self.copy(3, 0);
        self.greater(3, 3, 1); // xmm3 = (x > i32::MAX)
        self.packed(0xdb, 1, 3);
        self.packed(0xdf, 3, 0);
        self.copy(0, 3);
        self.packed(0xeb, 0, 1);
        // Clamp < i32::MIN.
        self.constant(1, (0xffff_ffff_8000_0000, 0xffff_ffff_8000_0000));
        self.copy(3, 1);
        self.greater(3, 3, 0); // xmm3 = (i32::MIN > x)
        self.packed(0xdb, 1, 3);
        self.packed(0xdf, 3, 0);
        self.copy(0, 3);
        self.packed(0xeb, 0, 1);
        self.saturated(2, 0);
        self.shuffle_words(0, 0, 0x08);
        self.only(8, 0);
    }

    /// Clears what is above the first `size` bytes. Changes RAX for 4 bytes.
    pub(super) fn only(&mut self, size: u32, reg: Reg) {
        match size {
            4 => {
                self.sse(0x66, false, 0x0f7e, reg, RAX);
                self.sse(0x66, false, 0x0f6e, reg, RAX);
            }
            8 => self.sse(0xf3, false, 0x0f7e, reg, reg),
            _ => {}
        }
    }

    /// Shifts all lanes by a number. Changes RAX and XMM3 for bytes.
    fn shift_lanes(&mut self, scale: u32, kind: u8, reg: Reg, by: u32) {
        let opcode = [0x71, 0x71, 0x72, 0x73][scale as usize];
        self.code.extend([0x66, 0x0f, opcode, 0xc0 | kind << 3 | reg, by as u8]);
        if scale == 0 {
            // The host has none for bytes, and those next to each other must not mix.
            let ones = if kind == LEFT { 0xff << by } else { 0xff >> by } & 0xff;
            let mask = ones * 0x0101_0101_0101_0101;
            self.constant(3, (mask, mask));
            self.packed(0xdb, reg, 3);
        }
    }

    /// Shifts signed lanes to the right. Changes RAX, XMM2 and XMM3.
    fn shift_signed(&mut self, scale: u32, reg: Reg, by: u32) {
        if matches!(scale, 1 | 2) {
            return self.shift_lanes(scale, 4, reg, by);
        }
        // Negative numbers are inverted before and after it.
        self.zeros(2);
        self.greater(scale, 2, reg);
        self.packed(0xef, reg, 2);
        self.shift_lanes(scale, RIGHT, reg, by);
        self.packed(0xef, reg, 2);
    }

    /// Lanes of twice the size, from the low eight bytes.
    fn widen(&mut self, scale: u32, unsigned: bool, reg: Reg) {
        let opcode = [0x20, 0x23, 0x25][scale as usize] + if unsigned { 0x10 } else { 0 };
        self.packed_more(opcode, reg, reg);
    }

    /// The low half of each lane of 2 << `scale` bytes, or the high one, next to each other.
    fn narrow_mask(scale: u32, high: bool) -> (u64, u64) {
        let size = 1 << scale;
        shuffle(|n| (n < 8).then(|| (2 * (n >> scale) + u32::from(high)) * size + n % size))
    }

    /// The low eight bytes of XMM0 become the lower half of Vd, or the upper one without a change of the other.
    fn set_half(&mut self, d: u32, upper: bool) {
        if upper {
            self.get(1, d, 0, 8);
            self.packed(0x6c, 1, 0);
            self.set_v(d, 1);
        } else {
            self.set_v(d, 0);
        }
    }

    /// The first element for all lanes. Changes XMM3 for bytes.
    fn broadcast(&mut self, scale: u32, reg: Reg) {
        match scale {
            0 => {
                self.zeros(3);
                self.packed_more(0, reg, 3);
            }
            1 => {
                self.code.extend([0xf2, 0x0f, 0x70, 0xc0 | reg << 3 | reg, 0]); // PSHUFLW
                self.packed(0x6c, reg, reg);
            }
            2 => self.shuffle_words(reg, reg, 0),
            _ => self.packed(0x6c, reg, reg),
        }
    }

    /// PSHUFD
    fn shuffle_words(&mut self, to: Reg, from: Reg, order: u8) {
        self.packed(0x70, to, from);
        self.byte(order);
    }

    /// Does one instruction for which [`can`] holds.
    pub(super) fn integer_instruction(&mut self, op: Op, word: u32) {
        match op {
            Op::Structures | Op::StructureElement => return self.structure(op, word),
            Op::Shll2
            | Op::Shll
            | Op::AddSubLong
            | Op::AddSubWide
            | Op::AbalAbdl
            | Op::Mull
            | Op::MlalMlsl
            | Op::MullElement
            | Op::MlalMlslElement
            | Op::Qdmull
            | Op::QdmullElement
            | Op::Qdmlal
            | Op::QdmlalElement
            | Op::Pmull => {
                return self.long(op, word);
            }
            Op::Uzp
            | Op::Trn
            | Op::Zip
            | Op::Ext
            | Op::Table
            | Op::DupGeneral
            | Op::DupElement
            | Op::Smov => {
                return self.permute(op, word);
            }
            _ => {}
        }
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let (u, scalar) = (bit(word, 29), bit(word, 28));
        let scale = bits(word, 22, 2);
        let size = if bit(word, 30) && !scalar { 16 } else { 8 };
        // Direct AVX/SSE paths into Vd without XMM0/XMM1 bounces for the hottest SIMD ops.
        match op {
            Op::Logic if !u && scale != 3 || u && scale == 0 => {
                if n == m && !u && (scale == 0 || scale == 2) {
                    // MOV Vd, Vn (encoded as ORR/AND Vd, Vn, Vn).
                    let from = self.hold_vector(n, true);
                    let known = self.held.vectors[from as usize].map_or(16, |h| h.size);
                    let to = self.hold_vector(d, false);
                    if to != from || known > size {
                        self.get(to, n, 0, size);
                    }
                    self.is_now(to, d, size);
                    return;
                }
                if n == m && u && scale == 0 {
                    // EOR Vd, Vn, Vn -> zero vector without reading Vn.
                    let to = self.hold_vector(d, false);
                    self.sse(0x66, false, 0x0fef, to, to);
                    self.is_now(to, d, size);
                    return;
                }
                let a = self.read(0, n, size, true);
                let b = self.read(1, m, size, true);
                let to = self.hold_vector(d, false);
                match (u, scale) {
                    (true, 0) => self.three(0x66, 0xef, to, a, b), // VPXOR
                    (false, 0) => self.three(0x66, 0xdb, to, a, b), // VPAND
                    (false, 1) => self.three(0x66, 0xdf, to, b, a), // VPANDN (~b & a)
                    _ => self.three(0x66, 0xeb, to, a, b),         // VPOR
                }
                self.is_now(to, d, size);
                return;
            }
            Op::AddSub if size == 16 => {
                let a = self.read(0, n, 16, true);
                let b = self.read(1, m, 16, true);
                let to = self.hold_vector(d, false);
                let opcode = if u {
                    [0xf8, 0xf9, 0xfa, 0xfb][scale as usize]
                } else {
                    [0xfc, 0xfd, 0xfe, 0xd4][scale as usize]
                };
                self.three(0x66, opcode, to, a, b);
                self.is_now(to, d, 16);
                return;
            }
            _ => {}
        }
        self.get(0, n, 0, size);
        let second = matches!(
            op,
            Op::AddSub
                | Op::Cmgt
                | Op::Cmge
                | Op::CmtstCmeq
                | Op::MaxInt
                | Op::MinInt
                | Op::Abd
                | Op::Aba
                | Op::Mul
                | Op::Pmul
                | Op::MlaMls
                | Op::Logic
                | Op::AddPair
                | Op::MaxPair
                | Op::MinPair
                | Op::Qadd
                | Op::Qsub
                | Op::Hadd
                | Op::Rhadd
                | Op::Hsub
                | Op::Dot
        );
        if second {
            self.get(1, m, 0, size);
        }
        match op {
            Op::Qadd | Op::Qsub => {
                self.clobber();
                let active = if scalar { 1 << scale } else { size };
                self.get_active(0, n, active);
                self.get_active(1, m, active);
                self.sat_add_sub_lanes(scale, u, op == Op::Qsub);
                self.zero_above(active, 0);
                self.set_v(d, 0);
                return;
            }
            Op::QaddOther => {
                // SUQADD (u=false): signed d + unsigned n -> signed d, via uqadd(d ^ S, n) ^ S.
                // USQADD (u=true): unsigned d + signed n -> unsigned d, via sqadd(d ^ S, n) ^ S.
                self.clobber();
                let active = if scalar { 1 << scale } else { size };
                self.get_active(0, d, active);
                self.get_active(1, n, active);
                let sign = [
                    0x8080_8080_8080_8080_u64,
                    0x8000_8000_8000_8000,
                    0x8000_0000_8000_0000,
                    1_u64 << 63,
                ][scale as usize];
                self.constant(2, (sign, sign));
                self.packed(0xef, 0, 2); // d ^ S
                self.sat_add_sub_lanes(scale, !u, false);
                self.constant(2, (sign, sign));
                self.packed(0xef, 0, 2); // res ^ S
                self.zero_above(active, 0);
                self.set_v(d, 0);
                return;
            }
            Op::QabsQneg => {
                self.clobber();
                let active = if scalar { 1 << scale } else { size };
                self.get_active(0, n, active);
                let min_val = [
                    0x8080_8080_8080_8080_u64,
                    0x8000_8000_8000_8000,
                    0x8000_0000_8000_0000,
                    1_u64 << 63,
                ][scale as usize];
                self.constant(2, (min_val, min_val));
                self.equal(scale, 2, 0); // xmm2 = all-1s iff lane == INT_MIN
                if u {
                    self.zeros(1);
                    self.subtract_lanes(scale, 1, 0);
                    self.copy(0, 1);
                } else if scale == 3 {
                    self.zeros(1);
                    self.greater(3, 1, 0);
                    self.packed(0xef, 0, 1);
                    self.subtract_lanes(3, 0, 1);
                } else {
                    self.packed_more(0x1c + scale as u8, 0, 0);
                }
                self.add_lanes(scale, 0, 2); // INT_MIN + (-1) == INT_MAX
                self.zeros(1);
                self.saturated(2, 1);
                self.zero_above(active, 0);
                self.set_v(d, 0);
                return;
            }
            Op::Qdmulh | Op::QdmulhElement => {
                self.clobber();
                let active = if scalar { 1 << scale } else { size };
                let element = op == Op::QdmulhElement;
                let round = if element { bit(word, 12) } else { u };
                self.get_active(0, n, active);
                if element {
                    let (high, low) = (bits(word, 11, 1), bits(word, 20, 2));
                    let (m_reg, at) = if scale == 1 {
                        (m & 15, 2 * (high << 2 | low))
                    } else {
                        (m, 4 * (high << 1 | low >> 1))
                    };
                    self.get(1, m_reg, at & !3, 4);
                    if at & 2 != 0 {
                        self.shift_lanes(2, RIGHT, 1, 16);
                    }
                    self.broadcast(scale, 1);
                    self.zero_above(active, 1);
                } else {
                    self.get_active(1, m, active);
                }
                if scale == 1 {
                    if round {
                        self.packed_more(0x0b, 0, 1); // PMULHRSW
                    } else {
                        self.copy(2, 0);
                        self.packed(0xe5, 2, 1); // PMULHW
                        self.packed(0xd5, 0, 1); // PMULLW
                        self.shift_lanes(1, LEFT, 2, 1);
                        self.shift_lanes(1, RIGHT, 0, 15);
                        self.packed(0xeb, 0, 2);
                    }
                    self.constant(2, (0x8000_8000_8000_8000, 0x8000_8000_8000_8000));
                    self.equal(1, 2, 0);
                    self.add_lanes(1, 0, 2); // 0x8000 -> 0x7fff
                    self.zeros(1);
                    self.saturated(2, 1);
                } else {
                    // scale == 2 (2S / 4S / S): even lanes via PMULDQ, then odd lanes if active > 4.
                    self.copy(2, 0);
                    self.packed_more(0x28, 2, 1); // PMULDQ even lanes (0, 2)
                    if round {
                        self.constant(3, (0x4000_0000, 0x4000_0000));
                        self.add_lanes(3, 2, 3);
                    }
                    self.shift_lanes(3, RIGHT, 2, 31);
                    if active > 4 {
                        self.shift_lanes(3, RIGHT, 0, 32);
                        self.shift_lanes(3, RIGHT, 1, 32);
                        self.packed_more(0x28, 0, 1); // PMULDQ odd lanes (1, 3)
                        if round {
                            self.constant(3, (0x4000_0000, 0x4000_0000));
                            self.add_lanes(3, 0, 3);
                        }
                        self.shift_lanes(3, RIGHT, 0, 31);
                        self.shift_lanes(3, LEFT, 0, 32);
                        self.shift_lanes(3, LEFT, 2, 32);
                        self.shift_lanes(3, RIGHT, 2, 32);
                        self.packed(0xeb, 0, 2);
                    } else {
                        self.copy(0, 2);
                        self.only(4, 0);
                    }
                    self.constant(2, (0x8000_0000_8000_0000, 0x8000_0000_8000_0000));
                    self.equal(2, 2, 0);
                    self.add_lanes(2, 0, 2); // 0x8000_0000 -> 0x7fff_ffff
                    self.zeros(1);
                    self.saturated(2, 1);
                }
                self.zero_above(active, 0);
                self.set_v(d, 0);
                return;
            }
            Op::Qrdmlah | Op::QrdmlahElement => {
                self.clobber();
                let active = if scalar { 1 << scale } else { size };
                let element = op == Op::QrdmlahElement;
                let subtract = if element { bit(word, 13) } else { bit(word, 11) };
                let halves = if active == 16 { 2 } else { 1 };
                for half in 0..halves {
                    let at_lane = 8 * half;
                    let half_bytes = active.min(8);
                    if scale == 1 {
                        self.get(0, n, at_lane, 8);
                        if half == 0 && half_bytes < 8 {
                            self.zero_above(half_bytes, 0);
                        }
                        self.widen(1, false, 0);
                        if element {
                            let (high, low) = (bits(word, 11, 1), bits(word, 20, 2));
                            let (m_reg, at) = (m & 15, 2 * (high << 2 | low));
                            self.get(1, m_reg, at & !3, 4);
                            if at & 2 != 0 {
                                self.shift_lanes(2, RIGHT, 1, 16);
                            }
                            self.broadcast(1, 1);
                        } else {
                            self.get(1, m, at_lane, 8);
                        }
                        if half == 0 && half_bytes < 8 {
                            self.zero_above(half_bytes, 1);
                        }
                        self.widen(1, false, 1);
                        self.multiply(2, 0, 1); // exact i32 a*b
                        if subtract {
                            self.zeros(1);
                            self.subtract_lanes(2, 1, 0);
                            self.copy(0, 1);
                        }
                        self.constant(1, (0x0000_4000_0000_4000, 0x0000_4000_0000_4000));
                        self.add_lanes(2, 0, 1);
                        self.shift_lanes(2, 4, 0, 15); // arithmetic >> 15
                        self.get(1, d, at_lane, 8);
                        if half == 0 && half_bytes < 8 {
                            self.zero_above(half_bytes, 1);
                        }
                        self.widen(1, false, 1);
                        self.add_lanes(2, 0, 1); // exact i32 sum
                        self.copy(2, 0);
                        self.packed(0x6b, 0, 0); // PACKSSDW -> low 4 x i16
                        self.copy(1, 0);
                        self.widen(1, false, 1);
                        self.saturated(1, 2);
                        self.only(8, 0);
                    } else {
                        // scale == 2 (2S / 4S / S): 2 lanes per half in i64.
                        self.get(0, n, at_lane, 8);
                        if half == 0 && half_bytes < 8 {
                            self.zero_above(half_bytes, 0);
                        }
                        self.widen(2, false, 0);
                        if element {
                            let (high, low) = (bits(word, 11, 1), bits(word, 20, 2));
                            let at = 4 * (high << 1 | low >> 1);
                            self.get(1, m, at, 4);
                            self.broadcast(2, 1);
                        } else {
                            self.get(1, m, at_lane, 8);
                        }
                        if half == 0 && half_bytes < 8 {
                            self.zero_above(half_bytes, 1);
                        }
                        self.widen(2, false, 1);
                        self.packed_more(0x28, 0, 1); // PMULDQ -> exact i64 a*b
                        if subtract {
                            self.zeros(1);
                            self.subtract_lanes(3, 1, 0);
                            self.copy(0, 1);
                        }
                        self.constant(1, (0x4000_0000, 0x4000_0000));
                        self.add_lanes(3, 0, 1);
                        self.shift_signed(3, 0, 31);
                        self.get(1, d, at_lane, 8);
                        if half == 0 && half_bytes < 8 {
                            self.zero_above(half_bytes, 1);
                        }
                        self.widen(2, false, 1);
                        self.add_lanes(3, 0, 1);
                        self.saturate_i64_to_i32();
                    }
                    if halves == 2 && half == 0 {
                        self.sse(0x66, true, 0x0f7e, 0, RDX);
                    }
                }
                if halves == 2 {
                    self.sse(0x66, true, 0x0f6e, 1, RDX);
                    self.packed(0x6c, 1, 0);
                    self.copy(0, 1);
                }
                self.zero_above(active, 0);
                self.set_v(d, 0);
                return;
            }
            Op::Hadd | Op::Rhadd => {
                let round = op == Op::Rhadd;
                if round && scale < 2 {
                    if !u {
                        let top = [0x8080_8080_8080_8080, 0x8000_8000_8000_8000][scale as usize];
                        self.constant(2, (top, top));
                        self.packed(0xef, 0, 2);
                        self.packed(0xef, 1, 2);
                    }
                    self.packed([0xe0, 0xe3][scale as usize], 0, 1); // PAVGB / PAVGW
                    if !u {
                        self.packed(0xef, 0, 2);
                    }
                } else {
                    // Hadd: (a & b) + ((a ^ b) >> 1). Rhadd: (a | b) - ((a ^ b) >> 1).
                    self.copy(2, 0);
                    self.packed(if round { 0xeb } else { 0xdb }, 0, 1); // POR or PAND
                    self.packed(0xef, 2, 1); // a ^ b
                    // Copy a^b to xmm1 so shift_signed (which uses xmm2, xmm3) has room.
                    self.copy(1, 2);
                    if u {
                        self.shift_lanes(scale, RIGHT, 1, 1);
                    } else {
                        self.shift_signed(scale, 1, 1);
                    }
                    if round {
                        self.subtract_lanes(scale, 0, 1);
                    } else {
                        self.add_lanes(scale, 0, 1);
                    }
                }
            }
            Op::Hsub => {
                // floor((a - b) / 2) = (a >> 1) - (b >> 1) - ((~a & b) & 1).
                let one = [0x0101_0101_0101_0101, 0x0001_0001_0001_0001, 0x0000_0001_0000_0001]
                    [scale as usize];
                self.copy(2, 0);
                self.packed(0xdf, 2, 1); // PANDN: ~a & b
                self.constant(3, (one, one));
                self.packed(0xdb, 2, 3); // borrow = (~a & b) & 1
                // Save borrow in RAX/RCX? No, subtract borrow from (a >> 1) after shifting!
                // Wait: shift_signed clobbers xmm2 and xmm3! So save borrow via stack? Even better:
                // compute borrow AFTER, or note: (~a & b) & 1 == ((a ^ b) & b) & 1.
                // Actually: shift a and b FIRST? No, shifting loses bit 0!
                // Compute a_sh = a >> 1, b_sh = b >> 1 while saving borrow in RDX/RCX via MOVQ/PEXTRQ?
                // Even cleaner: only scale == 0 uses xmm2 in shift_signed; for scale 1|2 shift_signed doesn't touch xmm2!
                // For ALL scales, stash borrow in RDX (low 64) and RCX (high 64):
                self.sse(0x66, true, 0x0f7e, 2, RDX);
                if size == 16 {
                    self.sse_3a(true, 0x16, 2, RCX, 1);
                }
                if u {
                    self.shift_lanes(scale, RIGHT, 0, 1);
                    self.shift_lanes(scale, RIGHT, 1, 1);
                } else {
                    self.shift_signed(scale, 0, 1);
                    self.shift_signed(scale, 1, 1);
                }
                self.subtract_lanes(scale, 0, 1);
                self.sse(0x66, true, 0x0f6e, 2, RDX);
                if size == 16 {
                    self.sse_3a(true, 0x22, 2, RCX, 1);
                }
                self.subtract_lanes(scale, 0, 2);
            }
            Op::AddSub if u => self.subtract_lanes(scale, 0, 1),
            Op::AddSub => self.add_lanes(scale, 0, 1),
            Op::Cmgt | Op::Cmge => {
                if u {
                    // The highest bit is changed, as the host only compares signed numbers.
                    let top = [0x8080_8080_8080_8080, 0x8000_8000_8000_8000, 0x8000_0000_8000_0000]
                        .get(scale as usize)
                        .copied()
                        .unwrap_or(1 << 63);
                    self.constant(2, (top, top));
                    self.packed(0xef, 0, 2);
                    self.packed(0xef, 1, 2);
                }
                if op == Op::Cmgt {
                    self.greater(scale, 0, 1);
                } else {
                    self.greater(scale, 1, 0);
                    self.copy(0, 1);
                    self.invert(0);
                }
            }
            Op::CmtstCmeq if u => self.equal(scale, 0, 1),
            Op::CmtstCmeq => {
                self.packed(0xdb, 0, 1);
                self.zeros(1);
                self.equal(scale, 0, 1);
                self.invert(0);
            }
            Op::CmgtCmgeZero | Op::CmltZero => {
                self.zeros(1);
                if op == Op::CmgtCmgeZero && !u {
                    self.greater(scale, 0, 1);
                } else {
                    self.greater(scale, 1, 0);
                    self.copy(0, 1);
                    if u && op == Op::CmgtCmgeZero {
                        self.invert(0);
                    }
                }
            }
            Op::CmeqCmleZero => {
                self.zeros(1);
                if u {
                    self.greater(scale, 0, 1);
                    self.invert(0);
                } else {
                    self.equal(scale, 0, 1);
                }
            }
            Op::AbsNeg => {
                self.zeros(1);
                if u {
                    self.subtract_lanes(scale, 1, 0);
                    self.copy(0, 1);
                } else if scale == 3 {
                    self.greater(3, 1, 0);
                    self.packed(0xef, 0, 1);
                    self.subtract_lanes(3, 0, 1);
                } else {
                    self.packed_more(0x1c + scale as u8, 0, 0);
                }
            }
            Op::Not => self.invert(0),
            Op::MaxInt | Op::MinInt => self.extreme(op == Op::MaxInt, u, scale, 0, 1),
            Op::Abd | Op::Aba => {
                self.copy(2, 0);
                self.extreme(true, u, scale, 0, 1);
                self.extreme(false, u, scale, 2, 1);
                self.subtract_lanes(scale, 0, 2);
                if op == Op::Aba {
                    self.get(1, d, 0, size);
                    self.add_lanes(scale, 0, 1);
                }
            }
            Op::Mul | Op::MlaMls | Op::MulElement | Op::MlaMlsElement => {
                let element = matches!(op, Op::MulElement | Op::MlaMlsElement);
                if element {
                    let (high, low) = (bits(word, 11, 1), bits(word, 20, 2));
                    let (m, at) = if scale == 1 {
                        (m & 15, 2 * (high << 2 | low))
                    } else {
                        (m, 4 * (high << 1 | low >> 1))
                    };
                    self.get(1, m, at & !3, 4);
                    if at & 2 != 0 {
                        self.shift_lanes(2, RIGHT, 1, 16);
                    }
                    self.broadcast(scale, 1);
                }
                self.multiply(scale, 0, 1);
                if matches!(op, Op::MlaMls | Op::MlaMlsElement) {
                    self.get(1, d, 0, size);
                    if if element { bit(word, 14) } else { u } {
                        self.subtract_lanes(scale, 1, 0);
                    } else {
                        self.add_lanes(scale, 1, 0);
                    }
                    self.copy(0, 1);
                }
            }
            Op::Pmul => {
                // 8-bit carryless multiply mod x^8 across all 16 byte lanes via Horner's method.
                self.zeros(2);
                for step in 0..8 {
                    if step != 0 {
                        self.packed(0xfc, 2, 2); // PADDB xmm2, xmm2 (<< 1 per byte)
                    }
                    self.zeros(3);
                    self.packed(0x64, 3, 1); // PCMPGTB xmm3, xmm1 (0xff iff bit 7 of b set)
                    self.packed(0xdb, 3, 0); // PAND xmm3, xmm0
                    self.packed(0xef, 2, 3); // PXOR xmm2, xmm3
                    if step < 7 {
                        self.packed(0xfc, 1, 1); // PADDB xmm1, xmm1
                    }
                }
                self.copy(0, 2);
            }
            Op::Shl | Op::Rshl | Op::Qshl | Op::Qrshl => {
                let round = matches!(op, Op::Rshl | Op::Qrshl);
                let sat = matches!(op, Op::Qshl | Op::Qrshl);
                if sat {
                    self.clobber();
                }
                let active = if scalar { 1 << scale } else { size };
                self.shift_by_lanes(scale, u, round, sat, active, n, m);
                self.zero_above(active, 0);
                self.set_v(d, 0);
                return;
            }
            Op::Logic => self.select(word, size),
            Op::ShrImm
            | Op::SraImm
            | Op::RshrImm
            | Op::RsraImm
            | Op::Sri
            | Op::ShlSli
            | Op::QshlImm
            | Op::Qshlu
            | Op::Shrn
            | Op::Qshrn
            | Op::Qshrun => {
                return self.shift_by_number(op, word, size);
            }
            Op::Cnt => {
                // A table for four bits, twice.
                self.constant(1, (0x0f0f_0f0f_0f0f_0f0f, 0x0f0f_0f0f_0f0f_0f0f));
                self.copy(2, 0);
                self.code.extend([0x66, 0x0f, 0x71, 0xd2, 4]); // PSRLW XMM2, 4
                self.packed(0xdb, 0, 1);
                self.packed(0xdb, 2, 1);
                self.constant(1, (0x0302_0201_0201_0100, 0x0403_0302_0302_0201));
                self.copy(3, 1);
                self.packed_more(0, 1, 0);
                self.packed_more(0, 3, 2);
                self.copy(0, 1);
                self.packed(0xfc, 0, 3);
            }
            Op::Rev64 | Op::Rev32Vector | Op::Rev16Vector => {
                let group = match op {
                    Op::Rev64 => 8,
                    Op::Rev32Vector => 4,
                    _ => 2,
                };
                self.shuffled(0, shuffle(|n| Some(n ^ (group - (1 << scale)))));
            }
            Op::Xtn => {
                self.get(0, n, 0, 16);
                self.shuffled(0, Self::narrow_mask(scale, false));
                return self.set_half(d, bit(word, 30));
            }
            Op::Qxtn | Op::Qxtun => {
                self.clobber();
                let in_bytes = if scalar { 2 << scale } else { 16 };
                self.get_active(0, n, in_bytes);
                let unsigned_out = op == Op::Qxtun || bit(word, 29);
                let unsigned_in = op == Op::Qxtn && bit(word, 29);
                self.narrow_saturate(scale, unsigned_out, unsigned_in);
                if scalar {
                    self.zero_above(1 << scale, 0);
                    return self.set_v(d, 0);
                }
                return self.set_half(d, bit(word, 30));
            }
            Op::AddpScalar => {
                self.get(0, n, 0, 16);
                self.shuffle_words(1, 0, 0x4e);
                self.packed(0xd4, 0, 1);
            }
            Op::Dot | Op::DotElement => {
                if op == Op::DotElement {
                    let index = bits(word, 11, 1) << 1 | bits(word, 21, 1);
                    let from = self.hold_vector(m, true);
                    self.sse(0x66, false, 0x0f70, 1, from); // PSHUFD (with REX for xmm8..15)
                    self.byte(0x55 * index as u8);
                }
                let widen_op = if u { 0x30 } else { 0x20 }; // PMOVZXBW / PMOVSXBW
                // Low 8 bytes -> 4 x i32 pair-products in xmm2.
                self.packed_more(widen_op, 2, 0);
                self.packed_more(widen_op, 3, 1);
                self.packed(0xf5, 2, 3); // PMADDWD xmm2, xmm3
                if size == 16 {
                    // High 8 bytes -> 4 x i32 pair-products in xmm0.
                    self.code.extend([0x66, 0x0f, 0x73, 0xd8, 8]); // PSRLDQ xmm0, 8
                    self.code.extend([0x66, 0x0f, 0x73, 0xd9, 8]); // PSRLDQ xmm1, 8
                    self.packed_more(widen_op, 0, 0);
                    self.packed_more(widen_op, 1, 1);
                    self.packed(0xf5, 0, 1); // PMADDWD xmm0, xmm1
                    self.packed_more(0x02, 2, 0); // PHADDD xmm2, xmm0 -> 4 dot sums
                } else {
                    self.packed_more(0x02, 2, 2); // PHADDD xmm2, xmm2 -> 2 dot sums
                }
                self.get(0, d, 0, size);
                self.add_lanes(2, 0, 2);
            }
            Op::AddSubHighNarrow => {
                self.get(0, n, 0, 16);
                self.get(1, m, 0, 16);
                if bit(word, 13) {
                    self.subtract_lanes(scale + 1, 0, 1);
                } else {
                    self.add_lanes(scale + 1, 0, 1);
                }
                if u {
                    let half = 1_u64 << ((8 << scale) - 1);
                    let width = 16 << scale;
                    let word_const =
                        (0..64 / width).fold(0_u64, |all, k| all | half << (k * width));
                    self.constant(1, (word_const, word_const));
                    self.add_lanes(scale + 1, 0, 1);
                }
                self.shuffled(0, Self::narrow_mask(scale, true));
                return self.set_half(d, bit(word, 30));
            }
            Op::RbitVector => {
                self.constant(1, (0x0f0f_0f0f_0f0f_0f0f, 0x0f0f_0f0f_0f0f_0f0f));
                self.copy(2, 0);
                self.code.extend([0x66, 0x0f, 0x71, 0xd2, 4]); // PSRLW xmm2, 4
                self.packed(0xdb, 0, 1); // low nibbles
                self.packed(0xdb, 2, 1); // high nibbles
                self.constant(1, (0x0e06_0a02_0c04_0800, 0x0f07_0b03_0d05_0901));
                self.copy(3, 1);
                self.packed_more(0, 1, 0); // PSHUFB(lut, lo)
                self.code.extend([0x66, 0x0f, 0x71, 0xf1, 4]); // PSLLW xmm1, 4
                self.packed_more(0, 3, 2); // PSHUFB(lut, hi)
                self.copy(0, 1);
                self.packed(0xeb, 0, 3);
            }
            Op::ClsClz => {
                let lane = 8 << scale;
                if !u {
                    // CLS(x) = CLZ(x ^ (x >>s (lane - 1))) - 1.
                    self.copy(1, 0);
                    self.shift_signed(scale, 1, lane - 1);
                    self.packed(0xef, 0, 1);
                }
                // Per-byte CLZ via two nibble lookups: clz(byte) = clz(hi) + (hi == 0 ? clz(lo) : 0).
                self.constant(1, (0x0f0f_0f0f_0f0f_0f0f, 0x0f0f_0f0f_0f0f_0f0f));
                self.copy(2, 0);
                self.code.extend([0x66, 0x0f, 0x71, 0xd2, 4]); // PSRLW xmm2, 4
                self.packed(0xdb, 0, 1); // xmm0 = lo nibble
                self.packed(0xdb, 2, 1); // xmm2 = hi nibble
                self.constant(1, (0x0101_0101_0202_0304, 0x0000_0000_0000_0000));
                self.copy(3, 1);
                self.packed_more(0, 1, 2); // xmm1 = clz(hi)
                self.packed_more(0, 3, 0); // xmm3 = clz(lo)
                self.zeros(0);
                self.equal(0, 0, 2); // xmm0 = (hi == 0)
                self.packed(0xdb, 3, 0); // xmm3 = (hi == 0) ? clz(lo) : 0
                self.copy(0, 1);
                self.add_lanes(0, 0, 3); // xmm0 = byte CLZ (0..=8)
                if scale >= 1 {
                    // Combine byte pairs -> 16-bit CLZ: hi_clz + (hi_clz == 8 ? lo_clz : 0).
                    self.copy(1, 0);
                    self.code.extend([0x66, 0x0f, 0x71, 0xd1, 8]); // PSRLW xmm1, 8 -> hi_clz
                    self.constant(2, (0x0008_0008_0008_0008, 0x0008_0008_0008_0008));
                    self.equal(1, 2, 1); // xmm2 = (hi_clz == 8)
                    self.code.extend([0x66, 0x0f, 0x71, 0xf0, 8]); // PSLLW xmm0, 8
                    self.code.extend([0x66, 0x0f, 0x71, 0xd0, 8]); // PSRLW xmm0, 8 -> lo_clz
                    self.packed(0xdb, 0, 2);
                    self.add_lanes(1, 0, 1); // xmm0 = 16-bit CLZ (0..=16)
                }
                if scale == 2 {
                    // Combine 16-bit pairs -> 32-bit CLZ: hi_clz + (hi_clz == 16 ? lo_clz : 0).
                    self.copy(1, 0);
                    self.code.extend([0x66, 0x0f, 0x72, 0xd1, 16]); // PSRLD xmm1, 16 -> hi_clz
                    self.constant(2, (0x0000_0010_0000_0010, 0x0000_0010_0000_0010));
                    self.equal(2, 2, 1); // xmm2 = (hi_clz == 16)
                    self.code.extend([0x66, 0x0f, 0x72, 0xf0, 16]); // PSLLD xmm0, 16
                    self.code.extend([0x66, 0x0f, 0x72, 0xd0, 16]); // PSRLD xmm0, 16 -> lo_clz
                    self.packed(0xdb, 0, 2);
                    self.add_lanes(2, 0, 1); // xmm0 = 32-bit CLZ (0..=32)
                }
                if !u {
                    let one =
                        [0x0101_0101_0101_0101_u64, 0x0001_0001_0001_0001, 0x0000_0001_0000_0001]
                            [scale as usize];
                    self.constant(1, (one, one));
                    self.subtract_lanes(scale, 0, 1);
                }
            }
            Op::AddPair => {
                if scale == 0 {
                    let even = Self::narrow_mask(0, false);
                    let odd = Self::narrow_mask(0, true);
                    if size == 16 {
                        self.shuffled(0, even);
                        self.packed_more(0, 1, 2);
                        self.packed(0x6c, 0, 1);
                        self.sse(0x66, true, 0x0f7e, 0, RDX);
                        self.sse_3a(true, 0x16, 0, RCX, 1);
                        self.get(0, n, 0, 16);
                        self.get(1, m, 0, 16);
                        self.shuffled(0, odd);
                        self.packed_more(0, 1, 2);
                        self.packed(0x6c, 0, 1);
                        self.copy(1, 0);
                        self.sse(0x66, true, 0x0f6e, 0, RDX);
                        self.sse_3a(true, 0x22, 0, RCX, 1);
                    } else {
                        self.packed(0x6c, 0, 1);
                        self.copy(1, 0);
                        self.shuffled(0, even);
                        self.shuffled(1, odd);
                    }
                    self.add_lanes(0, 0, 1);
                } else {
                    if size == 8 {
                        self.packed(0x6c, 0, 1);
                        self.copy(1, 0);
                    }
                    if scale == 3 {
                        self.copy(2, 0);
                        self.packed(0x6c, 0, 1);
                        self.packed(0x6d, 2, 1);
                        self.packed(0xd4, 0, 2);
                    } else {
                        self.packed_more(scale as u8, 0, 1);
                    }
                }
            }
            Op::AddAcross => {
                if scale == 0 {
                    self.zeros(1);
                    self.packed(0xf6, 0, 1); // PSADBW
                    if size == 16 {
                        self.shuffle_words(1, 0, 0x4e);
                        self.packed(0xd4, 0, 1);
                    }
                    self.sse(0x66, false, 0x0f7e, 0, RAX);
                    self.opcode_byte(false, 0x0fb6, RAX, RAX);
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                    self.set_v(d, 0);
                    return;
                }
                if size == 16 {
                    self.shuffle_words(1, 0, 0x4e);
                    self.add_lanes(scale, 0, 1);
                }
                if size == 16 || scale == 1 {
                    self.shuffle_words(1, 0, 0xb1);
                    self.add_lanes(scale, 0, 1);
                }
                self.sse(0x66, false, 0x0f7e, 0, RAX);
                if scale == 1 {
                    self.mov(false, RCX, RAX);
                    self.shift_by_flagless(RCX, 16);
                    self.lea(
                        false,
                        RAX,
                        super::Address { base: RAX, index: Some((RCX, 0)), offset: 0 },
                    );
                    self.rr(false, 0x0fb7, RAX, RAX);
                }
                self.sse(0x66, false, 0x0f6e, 0, RAX);
            }
            Op::AddLongPair | Op::AdalpPair => {
                let lane = 8 << scale;
                self.copy(1, 0);
                self.shift_lanes(scale + 1, LEFT, 0, lane);
                if u {
                    self.shift_lanes(scale + 1, RIGHT, 0, lane);
                    self.shift_lanes(scale + 1, RIGHT, 1, lane);
                } else {
                    self.shift_signed(scale + 1, 0, lane);
                    self.shift_signed(scale + 1, 1, lane);
                }
                self.add_lanes(scale + 1, 0, 1);
                if op == Op::AdalpPair {
                    self.get(1, d, 0, size);
                    self.add_lanes(scale + 1, 0, 1);
                }
            }
            Op::MaxPair | Op::MinPair => {
                let even = Self::narrow_mask(scale, false);
                let odd = Self::narrow_mask(scale, true);
                if size == 16 {
                    // Low half: even/odd of xmm0; high half: even/odd of xmm1.
                    self.copy(2, 0);
                    self.copy(3, 1);
                    // Wait: shuffled clobbers xmm2 and xmm3! Use PSHUFB with mask in xmm2:
                    // Even elements of xmm0 -> low 8 of xmm0; even of xmm1 -> low 8 of xmm1 -> PUNPCKLQDQ.
                    // First save odd elements of xmm0 and xmm1 in RDX/RCX via MOVQ.
                    self.shuffled(0, even);
                    self.packed_more(0, 1, 2); // xmm2 still holds `even` mask!
                    self.packed(0x6c, 0, 1); // xmm0 = all even elements
                    // Save xmm0? No, reload n and m (both held!) into xmm1 and xmm2?
                    // Better: compute odd into xmm1 using `self.get(1, n, 0, 16)` and `self.get(3, m, 0, 16)`.
                    self.sse(0x66, true, 0x0f7e, 0, RDX);
                    self.sse_3a(true, 0x16, 0, RCX, 1);
                    self.get(0, n, 0, 16);
                    self.get(1, m, 0, 16);
                    self.shuffled(0, odd);
                    self.packed_more(0, 1, 2);
                    self.packed(0x6c, 0, 1); // xmm0 = all odd elements
                    self.copy(1, 0);
                    self.sse(0x66, true, 0x0f6e, 0, RDX);
                    self.sse_3a(true, 0x22, 0, RCX, 1);
                } else {
                    self.packed(0x6c, 0, 1); // xmm0 = [n_lo, m_lo]
                    self.copy(1, 0);
                    self.shuffled(0, even);
                    self.shuffled(1, odd);
                }
                self.extreme(op == Op::MaxPair, u, scale, 0, 1);
            }
            Op::MaxAcross | Op::MinAcross => {
                let max = op == Op::MaxAcross;
                let mut active = size;
                while active > (1 << scale) {
                    active /= 2;
                    self.copy(1, 0);
                    self.code.extend([0x66, 0x0f, 0x73, 0xd9, active as u8]); // PSRLDQ xmm1, active
                    self.extreme(max, u, scale, 0, 1);
                }
                self.only(4, 0);
                if scale < 2 {
                    self.sse(0x66, false, 0x0f7e, 0, RAX);
                    if scale == 0 {
                        self.opcode_byte(false, 0x0fb6, RAX, RAX);
                    } else {
                        self.rr(false, 0x0fb7, RAX, RAX);
                    }
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                }
                self.set_v(d, 0);
                return;
            }
            Op::AddLongAcross => {
                match scale {
                    0 => {
                        if !u {
                            self.constant(1, (0x8080_8080_8080_8080, 0x8080_8080_8080_8080));
                            self.packed(0xef, 0, 1);
                            self.only(size, 0);
                        }
                        self.zeros(1);
                        self.packed(0xf6, 0, 1); // PSADBW
                        self.shuffle_words(1, 0, 0x4e);
                        self.packed(0xd4, 0, 1);
                        if !u {
                            self.sse(0x66, false, 0x0f7e, 0, RAX);
                            self.lea(
                                false,
                                RAX,
                                super::Address {
                                    base: RAX,
                                    index: None,
                                    offset: -(128 * size as i32),
                                },
                            );
                            self.rr(false, 0x0fb7, RAX, RAX);
                            self.sse(0x66, false, 0x0f6e, 0, RAX);
                        } else {
                            self.only(8, 0);
                        }
                    }
                    1 => {
                        self.widen(1, u, 0);
                        if size == 16 {
                            self.get(1, n, 8, 8);
                            self.widen(1, u, 1);
                            self.add_lanes(2, 0, 1);
                        }
                        self.shuffle_words(1, 0, 0x4e);
                        self.add_lanes(2, 0, 1);
                        self.shuffle_words(1, 0, 0xb1);
                        self.add_lanes(2, 0, 1);
                        self.only(4, 0);
                    }
                    _ => {
                        // scale == 2 (4S -> 64-bit sum; 2S is unallocated).
                        self.widen(2, u, 0);
                        self.get(1, n, 8, 8);
                        self.widen(2, u, 1);
                        self.add_lanes(3, 0, 1);
                        self.shuffle_words(1, 0, 0x4e);
                        self.add_lanes(3, 0, 1);
                        self.only(8, 0);
                    }
                }
                self.set_v(d, 0);
                return;
            }
            _ => unreachable!("{op:?} is not one that `can` allows"),
        }
        let size = if matches!(op, Op::AddpScalar | Op::AddLongAcross) { 8 } else { size };
        self.only(size, 0);
        self.set_v(d, 0);
    }

    /// Sets QC in FPSR when two are not the same. Changes the first one, RAX, RCX and the host's flags.
    fn saturated(&mut self, one: Reg, other: Reg) {
        self.equal(0, one, other);
        self.packed(0xd7, RAX, one); // PMOVMSKB
        self.rr(false, 0x33, RCX, RCX);
        self.ri(false, 7, RAX, 0xffff);
        self.opcode(0, false, 0x0f95, 0, 0, RCX, false); // SETNE
        self.byte(0xc0 | RCX);
        self.shift(false, 4, RCX, 27);
        self.rm(0, false, 0x09, RCX, Self::fpsr(), false);
    }

    /// A shift to the right without a change of the flags.
    fn shift_by_flagless(&mut self, reg: Reg, by: u32) {
        // The bits that leave below come back above, and are not wanted there.
        self.rotate(false, reg, reg, by);
        self.rr(false, 0x0fb7, reg, reg);
    }

    fn extreme(&mut self, max: bool, unsigned: bool, scale: u32, to: Reg, from: Reg) {
        match (scale, unsigned) {
            (0, true) => self.packed(if max { 0xde } else { 0xda }, to, from),
            (1, false) => self.packed(if max { 0xee } else { 0xea }, to, from),
            _ => {
                // Signed bytes and words of 32 bits, then unsigned ones of 16 and 32 bits.
                let first = if max { 0x3c } else { 0x38 };
                let more = match (scale, unsigned) {
                    (0, _) => 0,
                    (2, false) => 1,
                    (1, _) => 2,
                    _ => 3,
                };
                self.packed_more(first + more, to, from);
            }
        }
    }

    fn multiply(&mut self, scale: u32, to: Reg, from: Reg) {
        if scale == 0 {
            // 8-bit lane multiply via even/odd PMULLW (clobbers xmm2, xmm3, `from`).
            self.copy(2, to);
            self.copy(3, from);
            self.packed(0xd5, 2, 3); // PMULLW even bytes
            self.code.extend([0x66, 0x0f, 0x71, 0xf2, 8]); // PSLLW xmm2, 8
            self.code.extend([0x66, 0x0f, 0x71, 0xd2, 8]); // PSRLW xmm2, 8
            self.code.extend([0x66, 0x0f, 0x71, 0xd0 | to, 8]); // PSRLW to, 8
            self.code.extend([0x66, 0x0f, 0x71, 0xd0 | from, 8]); // PSRLW from, 8
            self.packed(0xd5, to, from); // PMULLW odd bytes
            self.code.extend([0x66, 0x0f, 0x71, 0xf0 | to, 8]); // PSLLW to, 8
            self.packed(0xeb, to, 2); // POR to, xmm2
        } else if scale == 1 {
            self.packed(0xd5, to, from);
        } else {
            self.packed_more(0x40, to, from);
        }
    }

    /// Saturates lanes of size `2 << scale` in `xmm0` down to `1 << scale` in the low 8 bytes of
    /// `xmm0`, updating `FPSR.QC`. Clobbers `xmm1..3`, `RAX`, `RCX`, and host flags.
    fn narrow_saturate(&mut self, scale: u32, unsigned_out: bool, unsigned_in: bool) {
        if scale == 2 {
            if unsigned_out && !unsigned_in {
                // Signed i64 -> unsigned u32 [0, 0xffff_ffff].
                self.copy(2, 0);
                self.zeros(1);
                self.greater(3, 1, 0); // xmm1 = (0 > x) i.e. x < 0
                self.packed(0xdf, 1, 0); // ~neg & x
                self.copy(0, 1);
                self.constant(1, (0xffff_ffff, 0xffff_ffff));
                self.copy(3, 0);
                self.greater(3, 3, 1); // xmm3 = (x > u32::MAX)
                self.packed(0xdb, 1, 3);
                self.packed(0xdf, 3, 0);
                self.copy(0, 3);
                self.packed(0xeb, 0, 1);
                self.saturated(2, 0);
                self.shuffle_words(0, 0, 0x08);
                self.only(8, 0);
            } else if unsigned_out {
                // Unsigned u64 -> unsigned u32 [0, 0xffff_ffff].
                self.copy(1, 0);
                self.shift_lanes(3, RIGHT, 1, 32); // [hi0, 0, hi1, 0]
                self.zeros(3);
                self.equal(2, 1, 3); // [hi0==0?-1:0, -1, hi1==0?-1:0, -1]
                self.invert(1); // [hi0!=0?-1:0, 0, hi1!=0?-1:0, 0]
                self.packed(0xeb, 0, 1);
                self.zeros(3);
                self.saturated(1, 3);
                self.shuffle_words(0, 0, 0x08);
                self.only(8, 0);
            } else {
                // Signed i64 -> signed i32 [-2^31, 2^31 - 1].
                self.saturate_i64_to_i32();
            }
        } else {
            self.copy(2, 0);
            if unsigned_in {
                // The host takes these for signed numbers. PMINUW or PMINUD.
                let most = [0x00ff_00ff_00ff_00ff, 0xffff_0000_ffff][scale as usize];
                self.constant(1, (most, most));
                self.packed_more([0x3a, 0x3b][scale as usize], 0, 1);
            }
            // PACKSSWB, PACKUSWB, PACKSSDW and PACKUSDW
            match (scale, unsigned_out) {
                (0, false) => self.packed(0x63, 0, 0),
                (0, true) => self.packed(0x67, 0, 0),
                (_, false) => self.packed(0x6b, 0, 0),
                (_, true) => self.packed_more(0x2b, 0, 0),
            }
            // QC, when they are not the same any more.
            self.copy(1, 0);
            self.widen(scale, unsigned_out, 1);
            self.saturated(1, 2);
            self.only(8, 0);
        }
    }

    /// Loads one chunk of `(a, count)` for variable shift into `(xmm0, xmm1)`.
    /// For `scale < 3`, produces 4 x 32-bit lanes; for `scale == 3`, produces 2 x 64-bit lanes.
    fn load_shift_chunk(
        &mut self,
        scale: u32,
        unsigned: bool,
        active: u32,
        chunk: u32,
        n: u32,
        m: u32,
    ) {
        if scale >= 2 {
            self.get_active(0, n, active);
            self.get_active(1, m, active);
            if scale == 3 {
                self.shift_lanes(3, LEFT, 1, 56);
                self.shift_signed(3, 1, 56);
            } else {
                self.shift_lanes(2, LEFT, 1, 24);
                self.shift_signed(2, 1, 24);
            }
        } else {
            let chunk_bytes = 4 << scale;
            if active < chunk_bytes {
                self.get_active(0, n, active);
                self.get_active(1, m, active);
            } else {
                self.get(0, n, chunk * chunk_bytes, chunk_bytes);
                self.get(1, m, chunk * chunk_bytes, chunk_bytes);
            }
            let widen_a = match (scale, unsigned) {
                (0, false) => 0x21, // PMOVSXBD
                (0, true) => 0x31,  // PMOVZXBD
                (_, false) => 0x23, // PMOVSXWD
                (_, true) => 0x33,  // PMOVZXWD
            };
            self.packed_more(widen_a, 0, 0);
            if scale == 0 {
                self.packed_more(0x21, 1, 1); // PMOVSXBD
            } else {
                self.packed_more(0x33, 1, 1); // PMOVZXWD
                self.shift_lanes(2, LEFT, 1, 24);
                self.shift_signed(2, 1, 24);
            }
        }
    }

    /// SSHL, USHL, SRSHL, URSHL, SQSHL, UQSHL, SQRSHL, UQRSHL across all scales and vector/scalar.
    #[allow(clippy::too_many_arguments)]
    fn shift_by_lanes(
        &mut self,
        scale: u32,
        unsigned: bool,
        round: bool,
        sat: bool,
        active: u32,
        n: u32,
        m: u32,
    ) {
        let wide = scale == 3;
        let work_scale = if wide { 3 } else { 2 };
        let chunk_bytes = if scale < 2 { 4 << scale } else { 16 };
        let chunks = if scale < 2 { active.div_ceil(chunk_bytes) } else { 1 };
        if chunks > 1 {
            self.code.extend([0x48, 0x8d, 0x64, 0x24, 0xf0]); // LEA RSP, [RSP - 16] (preserves flags)
        }
        for chunk in 0..chunks {
            self.load_shift_chunk(scale, unsigned, active, chunk, n, m);
            if !round && !sat {
                // Fast path: Shl without rounding or saturation.
                self.zeros(2);
                self.subtract_lanes(work_scale, 2, 1); // xmm2 = -count
                self.vex(wide, 1, 2, 3, 1, 0);
                self.code.extend([0x47, 0xc0 | 3 << 3 | 1]); // VPSLLV xmm3, xmm0, xmm1
                if wide && !unsigned {
                    // 64-bit signed right shift via VPSRLVQ on XOR-inverted value.
                    self.zeros(1);
                    self.greater(3, 1, 0); // xmm1 = sign_a
                    self.packed(0xef, 0, 1);
                    self.vex(true, 1, 2, 0, 2, 0);
                    self.code.extend([0x45, 0xc0 | 2]); // VPSRLVQ xmm0, xmm0, xmm2
                    self.packed(0xef, 0, 1);
                    self.zeros(1);
                    self.greater(3, 2, 1); // xmm2 = (-count > 0) == (count < 0)
                    self.packed(0xdb, 0, 2);
                } else {
                    self.vex(wide, 1, 2, 0, 2, 0);
                    self.code.extend([if unsigned { 0x45 } else { 0x46 }, 0xc0 | 2]);
                    if !unsigned {
                        self.shift_lanes(2, 4, 1, 31);
                        self.packed(0xdb, 0, 1);
                    }
                }
                self.packed(0xeb, 0, 3);
            } else {
                // Phase 1: Left shift (count >= 0), with saturation and FPSR.QC if `sat`.
                if !sat {
                    self.vex(wide, 1, 2, 0, 1, 0);
                    self.code.extend([0x47, 0xc0 | 1]); // VPSLLV xmm0, xmm0, xmm1
                } else {
                    self.vex(wide, 1, 2, 2, 1, 0);
                    self.code.extend([0x47, 0xc0 | 2 << 3 | 1]); // VPSLLV xmm2, xmm0, xmm1
                    self.copy(3, 2);
                    if scale < 2 {
                        let drop = 32 - (8 << scale);
                        self.shift_lanes(2, LEFT, 3, drop);
                        if unsigned {
                            self.shift_lanes(2, RIGHT, 3, drop);
                        } else {
                            self.shift_lanes(2, 4, 3, drop);
                        }
                    }
                    if wide && !unsigned {
                        // Signed 64-bit check = left >>_s count.
                        // Compute check in xmm2, freeing xmm3 for sign_left.
                        self.zeros(3);
                        self.greater(3, 3, 2); // xmm3 = sign_left
                        self.packed(0xef, 2, 3);
                        self.vex(true, 1, 2, 2, 1, 2);
                        self.code.extend([0x45, 0xc0 | 2 << 3 | 1]); // VPSRLVQ xmm2, xmm2, xmm1
                        self.packed(0xef, 2, 3); // xmm2 = check
                        self.equal(3, 2, 0); // xmm2 = (check == a)
                        self.invert(2); // xmm2 = (check != a)
                        self.zeros(3);
                        self.greater(3, 1, 3); // xmm1 = (count > 0)
                        self.packed(0xdb, 2, 1); // xmm2 = exact ovf
                        // Reload count to recompute left into xmm3.
                        self.get_active(1, m, active);
                        self.shift_lanes(3, LEFT, 1, 56);
                        self.zeros(3);
                        self.greater(3, 3, 1);
                        self.packed(0xef, 1, 3);
                        self.shift_lanes(3, RIGHT, 1, 56);
                        self.packed(0xef, 1, 3);
                        self.vex(true, 1, 2, 3, 1, 0);
                        self.code.extend([0x47, 0xc0 | 3 << 3 | 1]); // VPSLLVQ xmm3, xmm0, xmm1
                        // sign_a -> sat_val in xmm0 (i64::MAX ^ sign_a).
                        self.zeros(1);
                        self.greater(3, 1, 0); // xmm1 = sign_a
                        self.constant(0, (i64::MAX as u64, i64::MAX as u64));
                        self.packed(0xef, 0, 1); // xmm0 = sat_val
                        self.packed(0xdb, 0, 2); // xmm0 = sat_val & ovf
                        self.copy(1, 2);
                        self.packed(0xdf, 1, 3); // xmm1 = ~ovf & left
                        self.packed(0xeb, 0, 1); // xmm0 = left_sat
                        self.zeros(1);
                        self.saturated(2, 1);
                    } else {
                        // check = trunc(left) >> count in xmm3.
                        self.vex(wide, 1, 2, 3, 1, 3);
                        self.code.extend([if unsigned { 0x45 } else { 0x46 }, 0xc0 | 3 << 3 | 1]);
                        self.equal(work_scale, 0, 3); // xmm0 = (a == check)
                        self.invert(0); // xmm0 = (a != check)
                        // Mask ovf by (count > 0).
                        self.zeros(3);
                        self.greater(work_scale, 1, 3); // xmm1 = (count > 0)
                        self.packed(0xdb, 0, 1); // xmm0 = exact ovf
                        self.copy(3, 0); // xmm3 = exact ovf
                        if unsigned {
                            self.copy(0, 2);
                            self.packed(0xeb, 0, 3); // xmm0 = left | ovf
                            self.zeros(1);
                            self.saturated(3, 1);
                        } else {
                            // Reload a into xmm0 for sign_a.
                            self.load_shift_chunk(scale, unsigned, active, chunk, n, m);
                            self.shift_lanes(2, 4, 0, 31); // xmm0 = sign_a
                            let max_s = [
                                0x0000_007f_0000_007f_u64,
                                0x0000_7fff_0000_7fff,
                                0x7fff_ffff_7fff_ffff,
                            ][scale as usize];
                            self.constant(1, (max_s, max_s));
                            self.packed(0xef, 0, 1); // xmm0 = MAX_s ^ sign_a
                            self.packed(0xdb, 0, 3); // sat_val & ovf
                            self.copy(1, 3);
                            self.packed(0xdf, 1, 2); // ~ovf & left
                            self.packed(0xeb, 0, 1); // xmm0 = left_sat
                            self.zeros(1);
                            self.saturated(3, 1);
                        }
                    }
                }
                // Save left_result (xmm0) in RCX (low 64) and RDX (high 64).
                // RCX and RDX are preserved across Phase 2 (no `saturated` call there).
                self.sse(0x66, true, 0x0f7e, 0, RCX);
                self.sse_3a(true, 0x16, 0, RDX, 1);

                // Phase 2: Right shift (count < 0), with optional rounding.
                self.load_shift_chunk(scale, unsigned, active, chunk, n, m);
                self.zeros(2);
                self.subtract_lanes(work_scale, 2, 1); // xmm2 = right = -count
                if round {
                    let one = if wide { 1_u64 } else { 0x0000_0001_0000_0001 };
                    self.constant(3, (one, one));
                    self.copy(1, 2);
                    self.subtract_lanes(work_scale, 1, 3); // xmm1 = right - 1
                    if wide && !unsigned {
                        self.zeros(3);
                        self.greater(3, 3, 0); // xmm3 = sign_a
                        self.packed(0xef, 0, 3); // a ^ sign_a
                        self.vex(true, 1, 2, 1, 1, 0);
                        self.code.extend([0x45, 0xc0 | 1 << 3 | 1]); // VPSRLVQ xmm1, xmm0, xmm1
                        self.packed(0xef, 1, 3); // a >>_s (right - 1)
                        self.vex(true, 1, 2, 0, 2, 0);
                        self.code.extend([0x45, 0xc0 | 2]); // VPSRLVQ xmm0, xmm0, xmm2
                        self.packed(0xef, 0, 3); // a >>_s right
                        self.constant(3, (1, 1));
                        self.packed(0xdb, 1, 3); // round_bit
                        self.add_lanes(3, 0, 1);
                    } else {
                        self.vex(wide, 1, 2, 3, 1, 0);
                        self.code.extend([if unsigned { 0x45 } else { 0x46 }, 0xc0 | 3 << 3 | 1]);
                        self.constant(1, (one, one));
                        self.packed(0xdb, 3, 1); // xmm3 = round_bit
                        self.vex(wide, 1, 2, 0, 2, 0);
                        self.code.extend([if unsigned { 0x45 } else { 0x46 }, 0xc0 | 2]);
                        self.add_lanes(work_scale, 0, 3);
                    }
                } else if wide && !unsigned {
                    self.zeros(3);
                    self.greater(3, 3, 0); // xmm3 = sign_a
                    self.packed(0xef, 0, 3);
                    self.vex(true, 1, 2, 0, 2, 0);
                    self.code.extend([0x45, 0xc0 | 2]);
                    self.packed(0xef, 0, 3);
                } else {
                    self.vex(wide, 1, 2, 0, 2, 0);
                    self.code.extend([if unsigned { 0x45 } else { 0x46 }, 0xc0 | 2]);
                }
                // Mask right_result by (right > 0), i.e., (count < 0).
                self.zeros(1);
                self.greater(work_scale, 2, 1);
                self.packed(0xdb, 0, 2);
                // Merge saved left_result from RCX/RDX.
                self.sse(0x66, true, 0x0f6e, 1, RCX);
                self.sse_3a(true, 0x22, 1, RDX, 1);
                self.packed(0xeb, 0, 1);
            }
            if scale < 2 {
                let pack = if scale == 0 {
                    shuffle(|k| (k < 4).then_some(4 * k))
                } else {
                    Self::narrow_mask(1, false)
                };
                self.shuffled(0, pack);
                if chunks > 1 {
                    let addr =
                        Address { base: RSP, index: None, offset: (chunk * chunk_bytes) as i32 };
                    self.rm(0x66, scale == 1, 0x0f7e, 0, addr, false);
                }
            }
        }
        if chunks > 1 {
            let addr = Address { base: RSP, index: None, offset: 0 };
            self.load_vector(0, if active > 8 { 16 } else { 8 }, addr);
            self.code.extend([0x48, 0x8d, 0x64, 0x24, 0x10]); // LEA RSP, [RSP + 16] (preserves flags)
        }
    }

    /// AND and its relatives, and BSL, BIT and BIF.
    fn select(&mut self, word: u32, size: u32) {
        let d = bits(word, 0, 5);
        let kind = bits(word, 22, 2);
        if !bit(word, 29) || kind == 0 {
            if kind & 1 == 1 {
                self.invert(1);
            }
            let opcode = match (bit(word, 29), kind) {
                (true, _) => 0xef,
                (_, 0 | 1) => 0xdb,
                _ => 0xeb,
            };
            return self.packed(opcode, 0, 1);
        }
        self.get(2, d, 0, size);
        if kind == 1 {
            // Vd says where Vn is taken, and where Vm.
            self.packed(0xef, 0, 1);
            self.packed(0xdb, 0, 2);
            self.packed(0xef, 0, 1);
        } else {
            // Vm says where Vn is taken, or where not.
            if kind == 3 {
                self.invert(1);
            }
            self.packed(0xef, 0, 2);
            self.packed(0xdb, 0, 1);
            self.packed(0xef, 0, 2);
        }
    }

    fn shift_by_number(&mut self, op: Op, word: u32, size: u32) {
        let (d, n) = (bits(word, 0, 5), bits(word, 5, 5));
        let number = bits(word, 16, 7);
        let scale = number.ilog2() - 3;
        let lane = 8 << scale;
        match op {
            Op::Shrn | Op::Qshrn | Op::Qshrun => {
                let scalar = bit(word, 28);
                let in_bytes = if scalar { 2 << scale } else { 16 };
                let by = 2 * lane - number;
                let rounded = bit(word, 11);
                if op == Op::Shrn {
                    self.get(0, n, 0, 16);
                    if rounded {
                        let half = 1_u64 << (by - 1);
                        let width = 2 * lane;
                        let half_word = (0..64 / width).fold(0, |all, k| all | half << (k * width));
                        self.constant(1, (half_word, half_word));
                        self.add_lanes(scale + 1, 0, 1);
                    }
                    self.shift_lanes(scale + 1, RIGHT, 0, by);
                    self.shuffled(0, Self::narrow_mask(scale, false));
                    return self.set_half(d, bit(word, 30));
                }
                self.clobber();
                self.get_active(0, n, in_bytes);
                let unsigned_in = op == Op::Qshrn && bit(word, 29);
                let unsigned_out = op == Op::Qshrun || bit(word, 29);
                let wide_lane = 2 * lane;
                if rounded {
                    self.copy(1, 0);
                    self.shift_lanes(scale + 1, LEFT, 1, wide_lane - by);
                    self.shift_lanes(scale + 1, RIGHT, 1, wide_lane - 1);
                }
                if unsigned_in {
                    self.shift_lanes(scale + 1, RIGHT, 0, by);
                } else {
                    self.shift_signed(scale + 1, 0, by);
                }
                if rounded {
                    self.add_lanes(scale + 1, 0, 1);
                }
                self.narrow_saturate(scale, unsigned_out, unsigned_in);
                if scalar {
                    self.zero_above(1 << scale, 0);
                    return self.set_v(d, 0);
                }
                return self.set_half(d, bit(word, 30));
            }
            Op::QshlImm | Op::Qshlu => {
                self.clobber();
                let scalar = bit(word, 28);
                let active = if scalar { 1 << scale } else { size };
                let by = number - lane;
                self.get_active(0, n, active);
                if op == Op::Qshlu {
                    self.zeros(1);
                    self.greater(scale, 1, 0); // xmm1 = (0 >_s a)
                    self.packed(0xdf, 1, 0); // xmm1 = clamped = max(a, 0)
                    self.copy(0, 1);
                    if by != 0 {
                        self.shift_lanes(scale, LEFT, 0, by);
                    }
                    self.copy(2, 0);
                    if by != 0 {
                        self.shift_lanes(scale, RIGHT, 2, by);
                    }
                    self.equal(scale, 1, 2); // xmm1 = (clamped == check)
                    self.invert(1); // xmm1 = ovf
                    self.packed(0xeb, 0, 1); // res | ovf
                    self.get_active(1, n, active);
                    self.saturated(2, 1); // check != orig_a iff negative or overflowed
                } else if by != 0 {
                    if bit(word, 29) {
                        self.copy(1, 0);
                        self.shift_lanes(scale, LEFT, 0, by);
                        self.copy(2, 0);
                        self.shift_lanes(scale, RIGHT, 2, by);
                        self.equal(scale, 2, 1);
                        self.invert(2); // xmm2 = ovf
                        self.packed(0xeb, 0, 2);
                        self.zeros(1);
                        self.saturated(2, 1);
                    } else {
                        self.shift_lanes(scale, LEFT, 0, by);
                        self.copy(1, 0);
                        self.shift_signed(scale, 1, by); // xmm1 = check
                        self.get_active(2, n, active); // xmm2 = orig_a
                        self.equal(scale, 1, 2);
                        self.invert(1); // xmm1 = ovf
                        self.zeros(3);
                        self.greater(scale, 3, 2); // xmm3 = sign_a
                        let max_s = [
                            0x7f7f_7f7f_7f7f_7f7f_u64,
                            0x7fff_7fff_7fff_7fff,
                            0x7fff_ffff_7fff_ffff,
                            i64::MAX as u64,
                        ][scale as usize];
                        self.constant(2, (max_s, max_s)); // low == high preserves xmm3
                        self.packed(0xef, 2, 3); // xmm2 = MAX_s ^ sign_a
                        self.packed(0xdb, 2, 1); // sat_val & ovf
                        self.copy(3, 1);
                        self.packed(0xdf, 3, 0); // ~ovf & res
                        self.copy(0, 2);
                        self.packed(0xeb, 0, 3);
                        self.zeros(2);
                        self.saturated(1, 2);
                    }
                }
                self.zero_above(active, 0);
                return self.set_v(d, 0);
            }
            Op::Sri => {
                let by = 2 * lane - number;
                if by >= lane {
                    self.get(0, d, 0, size);
                } else {
                    self.shift_lanes(scale, RIGHT, 0, by);
                    if by != 0 {
                        self.get(1, d, 0, size);
                        let high = (u64::MAX >> (64 - lane)) & !(u64::MAX >> (64 - (lane - by)));
                        let mask = (0..64 / lane).fold(0, |all, k| all | high << (k * lane));
                        self.constant(2, (mask, mask));
                        self.packed(0xdb, 1, 2);
                        self.packed(0xeb, 0, 1);
                    }
                }
            }
            Op::ShlSli => {
                let by = number - lane;
                self.shift_lanes(scale, LEFT, 0, by);
                if bit(word, 29) && by != 0 {
                    self.get(1, d, 0, size);
                    let low = u64::MAX >> (64 - by);
                    let mask = (0..64 / lane).fold(0, |all, n| all | low << (n * lane));
                    self.constant(2, (mask, mask));
                    self.packed(0xdb, 1, 2);
                    self.packed(0xeb, 0, 1);
                }
            }
            _ => {
                let by = 2 * lane - number;
                let rounded = matches!(op, Op::RshrImm | Op::RsraImm);
                if rounded {
                    // The highest bit of those that leave.
                    self.copy(1, 0);
                    self.shift_lanes(scale, LEFT, 1, lane - by);
                    self.shift_lanes(scale, RIGHT, 1, lane - 1);
                }
                if bit(word, 29) {
                    self.shift_lanes(scale, RIGHT, 0, by);
                } else {
                    self.shift_signed(scale, 0, by);
                }
                if rounded {
                    self.add_lanes(scale, 0, 1);
                }
                if matches!(op, Op::SraImm | Op::RsraImm) {
                    self.get(1, d, 0, size);
                    self.add_lanes(scale, 0, 1);
                }
            }
        }
        self.only(size, 0);
        self.set_v(d, 0);
    }

    /// Those that make lanes of twice the size.
    fn long(&mut self, op: Op, word: u32) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let scalar = bit(word, 28);
        let (u, half) = (bit(word, 29), if bit(word, 30) && !scalar { 8 } else { 0 });
        let mut scale = bits(word, 22, 2);
        if op == Op::Shll2 {
            scale = bits(word, 16, 7).ilog2() - 3;
        }
        if op == Op::Pmull && scale == 3 {
            self.get(0, n, half, 8);
            self.get(1, m, half, 8);
            self.code.extend([0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x00]); // PCLMULQDQ xmm0, xmm1, 0
            return self.set_v(d, 0);
        }
        if op == Op::AddSubWide {
            self.get(0, n, 0, 16);
        } else {
            self.get(0, n, half, 8);
            self.widen(scale, u || op == Op::Pmull, 0);
        }
        if matches!(op, Op::Shll2 | Op::Shll) {
            let lane = 8 << scale;
            let by = if op == Op::Shll { lane } else { bits(word, 16, 7) - lane };
            if by != 0 {
                self.shift_lanes(scale + 1, LEFT, 0, by);
            }
            return self.set_v(d, 0);
        }
        let element = matches!(
            op,
            Op::MullElement | Op::MlalMlslElement | Op::QdmullElement | Op::QdmlalElement
        );
        if element {
            let (high, low) = (bits(word, 11, 1), bits(word, 20, 2));
            let (m, at) = if scale == 1 {
                (m & 15, 2 * (high << 2 | low))
            } else {
                (m, 4 * (high << 1 | low >> 1))
            };
            self.get(1, m, at & !3, 4);
            if at & 2 != 0 {
                self.shift_lanes(2, RIGHT, 1, 16);
            }
            self.broadcast(scale, 1);
        } else {
            self.get(1, m, half, 8);
        }
        self.widen(scale, u || op == Op::Pmull, 1);
        let subtract = if element { bit(word, 14) } else { bit(word, 13) };
        match op {
            Op::Qdmull | Op::QdmullElement | Op::Qdmlal | Op::QdmlalElement => {
                self.clobber();
                let active_out = if scalar { 2 << scale } else { 16 };
                if scalar {
                    self.zero_above(active_out, 0);
                    self.zero_above(active_out, 1);
                }
                if scale == 2 {
                    self.packed_more(0x28, 0, 1); // PMULDQ -> exact i64 a*b
                } else {
                    self.multiply(2, 0, 1); // PMULLD -> exact i32 a*b
                }
                // Double with saturation: 2*a*b wraps to INT_MIN iff a == MIN && b == MIN.
                self.shift_lanes(scale + 1, LEFT, 0, 1);
                let min_val = if scale == 2 { 1_u64 << 63 } else { 0x8000_0000_8000_0000 };
                self.constant(2, (min_val, min_val));
                self.equal(scale + 1, 2, 0);
                self.add_lanes(scale + 1, 0, 2); // INT_MIN -> INT_MAX
                self.zeros(1);
                self.saturated(2, 1);
                if matches!(op, Op::Qdmlal | Op::QdmlalElement) {
                    self.copy(1, 0);
                    self.get_active(0, d, active_out);
                    self.sat_add_sub_lanes(scale + 1, false, subtract);
                }
                self.zero_above(active_out, 0);
            }
            Op::AddSubLong | Op::AddSubWide if subtract => self.subtract_lanes(scale + 1, 0, 1),
            Op::AddSubLong | Op::AddSubWide => self.add_lanes(scale + 1, 0, 1),
            Op::AbalAbdl => {
                self.subtract_lanes(scale + 1, 0, 1);
                if scale + 1 == 3 {
                    self.zeros(1);
                    self.greater(3, 1, 0);
                    self.packed(0xef, 0, 1);
                    self.subtract_lanes(3, 0, 1);
                } else {
                    self.packed_more(0x1c + (scale + 1) as u8, 0, 0);
                }
                if !bit(word, 13) {
                    self.get(1, d, 0, 16);
                    self.add_lanes(scale + 1, 0, 1);
                }
            }
            Op::Pmull => {
                // scale == 0 (8B -> 8H): 8-bit carryless multiply across 8 x u16 lanes.
                self.zeros(2);
                for bit_i in 0..8_u32 {
                    self.copy(3, 1);
                    if bit_i != 0 {
                        self.code.extend([0x66, 0x0f, 0x71, 0xd3, bit_i as u8]); // PSRLW xmm3, bit_i
                    }
                    self.code.extend([0x66, 0x0f, 0x71, 0xf3, 15]); // PSLLW xmm3, 15
                    self.code.extend([0x66, 0x0f, 0x71, 0xe3, 15]); // PSRAW xmm3, 15 (mask)
                    self.packed(0xdb, 3, 0); // PAND xmm3, xmm0
                    if bit_i != 0 {
                        self.code.extend([0x66, 0x0f, 0x71, 0xf3, bit_i as u8]); // PSLLW xmm3, bit_i
                    }
                    self.packed(0xef, 2, 3); // PXOR xmm2, xmm3
                }
                self.copy(0, 2);
            }
            _ => {
                match (scale, u) {
                    (2, true) => self.packed(0xf4, 0, 1),
                    (2, false) => self.packed_more(0x28, 0, 1),
                    _ => self.multiply(scale + 1, 0, 1),
                }
                if matches!(op, Op::MlalMlsl | Op::MlalMlslElement) {
                    self.get(1, d, 0, 16);
                    if subtract {
                        self.subtract_lanes(scale + 1, 1, 0);
                    } else {
                        self.add_lanes(scale + 1, 1, 0);
                    }
                    self.copy(0, 1);
                }
            }
        }
        self.set_v(d, 0);
    }

    fn permute(&mut self, op: Op, word: u32) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let size = if bit(word, 30) { 16 } else { 8 };
        let scale = bits(word, 22, 2);
        let other = bit(word, 14);
        match op {
            Op::DupGeneral | Op::DupElement => {
                let scale = m.trailing_zeros();
                if op == Op::DupElement && size == 16 && scale >= 2 {
                    let vn = self.hold_vector(n, true);
                    let to = self.hold_vector(d, false);
                    let lane = (m >> (scale + 1)) as u8;
                    let imm = if scale == 2 {
                        lane * 0x55
                    } else if lane == 0 {
                        0x44
                    } else {
                        0xee
                    };
                    self.sse(0x66, false, 0x0f70, to, vn); // PSHUFD
                    self.byte(imm);
                    self.is_now(to, d, 16);
                    return;
                }
                if op == Op::DupGeneral {
                    let from = self.x(n, RAX);
                    self.xmm_from(0, from);
                } else {
                    let at = (m >> (scale + 1)) << scale;
                    if scale < 2 {
                        self.take_lane(RAX, n, at, scale);
                        self.xmm_from(0, RAX);
                    } else {
                        self.get(0, n, at, 1 << scale);
                    }
                }
                self.broadcast(scale, 0);
                self.only(size, 0);
                return self.set_v(d, 0);
            }
            Op::Smov => {
                let place = m;
                let scale = place.trailing_zeros();
                let at = (place >> (scale + 1)) << scale;
                let to = self.result(d);
                self.take_lane(to, n, at, scale);
                let wide = bit(word, 30);
                match scale {
                    0 => self.opcode_byte(wide, 0x0fbe, to, to),
                    1 => self.rr(wide, 0x0fbf, to, to),
                    _ => self.rr(true, 0x63, to, to),
                }
                return;
            }
            Op::Table => {
                let count = bits(word, 13, 2) + 1;
                let keep = bit(word, 12);
                self.get(1, m, 0, size);
                if count == 1 && !keep {
                    self.get(0, n, 0, 16);
                    // PSHUFB gives zero for a number from 128 on, and this should be so from 16 on.
                    self.constant(2, (0x7070_7070_7070_7070, 0x7070_7070_7070_7070));
                    self.packed(0xdc, 1, 2);
                    self.packed_more(0, 0, 1);
                } else {
                    self.zeros(0);
                    for k in 0..count {
                        // Each table register is copied immediately into scratch XMM2, so release
                        // earlier input pins to keep 4-register TBL/TBX within the dynamic pool.
                        self.pinned_vectors = 0;
                        self.get(2, (n + k) % 32, 0, 16);
                        self.constant(3, (0x7070_7070_7070_7070, 0x7070_7070_7070_7070));
                        self.packed(0xdc, 3, 1);
                        self.packed_more(0, 2, 3);
                        self.packed(0xeb, 0, 2);
                        if k + 1 < count {
                            self.constant(3, (0x1010_1010_1010_1010, 0x1010_1010_1010_1010));
                            self.packed(0xf8, 1, 3);
                        }
                    }
                    if keep {
                        self.get(1, m, 0, size);
                        let pad = u64::from(128 - 16 * count) * 0x0101_0101_0101_0101;
                        self.constant(3, (pad, pad));
                        self.packed(0xdc, 3, 1);
                        self.zeros(2);
                        self.packed(0x64, 2, 3); // PCMPGTB: 0 > x iff bit 7 set (idx >= 16*count)
                        self.get(3, d, 0, size);
                        self.packed(0xdb, 3, 2);
                        self.packed(0xeb, 0, 3);
                    }
                }
                self.only(size, 0);
                return self.set_v(d, 0);
            }
            _ => {}
        }
        self.get(0, n, 0, size);
        self.get(1, m, 0, size);
        match op {
            Op::Ext => {
                let from = bits(word, 11, 4) as u8;
                if size == 16 {
                    self.code.extend([0x66, 0x0f, 0x3a, 0x0f, 0xc8, from]); // PALIGNR XMM1, XMM0
                    self.copy(0, 1);
                } else {
                    self.packed(0x6c, 0, 1);
                    self.code.extend([0x66, 0x0f, 0x73, 0xd8, from]); // PSRLDQ XMM0
                }
            }
            _ if scale == 3 => self.packed(if other { 0x6d } else { 0x6c }, 0, 1),
            Op::Zip if size == 16 && other => self.lanes([0x68, 0x69, 0x6a, 0], scale, 0, 1),
            Op::Zip => {
                self.lanes([0x60, 0x61, 0x62, 0], scale, 0, 1);
                if other {
                    self.code.extend([0x66, 0x0f, 0x73, 0xd8, 8]); // PSRLDQ XMM0
                }
            }
            Op::Uzp => {
                let mask = Self::narrow_mask(scale, other);
                if size == 16 {
                    self.shuffled(0, mask);
                    self.packed_more(0, 1, 2);
                    self.packed(0x6c, 0, 1);
                } else {
                    self.packed(0x6c, 0, 1);
                    self.shuffled(0, mask);
                }
            }
            _ => {
                // TRN: one of each pair of lanes, from both.
                let lane = 8 << scale;
                if other {
                    self.shift_lanes(scale + 1, RIGHT, 0, lane);
                    self.shift_lanes(scale + 1, RIGHT, 1, lane);
                    self.shift_lanes(scale + 1, LEFT, 1, lane);
                } else {
                    self.shift_lanes(scale + 1, LEFT, 0, lane);
                    self.shift_lanes(scale + 1, RIGHT, 0, lane);
                    self.shift_lanes(scale + 1, LEFT, 1, lane);
                }
                self.packed(0xeb, 0, 1);
            }
        }
        self.only(size, 0);
        self.set_v(d, 0);
    }

    /// The same as [`Self::constant`] for any register, and without a change of another one but RAX.
    fn mask(&mut self, to: Reg, (low, high): (u64, u64)) {
        self.number(RAX, low);
        self.sse(0x66, true, 0x0f6e, to, RAX); // MOVQ
        self.number(RAX, high);
        self.sse_3a(true, 0x22, to, RAX, 1); // PINSRQ
    }

    /// VPSHUFB: `reg` with its bytes in the order of `mask`.
    fn shuffle_by(&mut self, reg: Reg, mask: Reg) {
        self.vpshufb(reg, reg, mask);
    }

    /// VPSHUFB: `to` gets bytes of `src` selected by `mask` (zeros where bit 7 of mask byte is set).
    fn vpshufb(&mut self, to: Reg, src: Reg, mask: Reg) {
        self.vex(false, 1, 2, to, mask, src);
        self.code.extend([0, 0xc0 | (to & 7) << 3 | mask & 7]);
    }

    /// LD2, LD4, ST2 and ST4: element by element, `count` registers in turn.
    fn interleaved(&mut self, word: u32, base: Reg, count: u32) {
        let (first, scale) = (bits(word, 0, 5), bits(word, 10, 2));
        let (load, q) = (bit(word, 22), bit(word, 30));
        // What is in memory for one register, in each 16 bytes.
        let (size, part) = (1 << scale, 16 / count);
        let parts = if q { count } else { count / 2 };
        let mem = self.resolve_guest(base, 0, parts * 16, !load);
        let at = |s: u32| Address { offset: 16 * s as i32, ..mem };
        if !load {
            let from: Vec<Reg> =
                (0..count).map(|s| self.hold_vector((first + s) % 32, true)).collect();
            let back = shuffle(|n| {
                let (element, byte) = (n / size, n % size);
                Some(element % count * part + element / count * size + byte)
            });
            for half in 0..if q { 2 } else { 1 } {
                let upper = 8 * half as u8;
                if count == 2 || scale == 3 {
                    // One after the other from both.
                    let opcode = [0x60, 0x61, 0x62, if half == 0 { 0x6c } else { 0x65 }];
                    let opcode = opcode[scale as usize] + upper;
                    self.three(0x66, opcode, 0, from[0], from[1]);
                    if count == 4 {
                        self.three(0x66, opcode, 1, from[2], from[3]);
                    }
                } else {
                    self.three(0x66, 0x62 + upper, 2, from[0], from[1]);
                    self.three(0x66, 0x62 + upper, 3, from[2], from[3]);
                    self.three(0x66, 0x6c, 0, 2, 3);
                    self.three(0x66, 0x6d, 1, 2, 3);
                    if scale < 2 {
                        self.mask(2, back);
                        self.shuffle_by(0, 2);
                        self.shuffle_by(1, 2);
                    }
                }
                self.place();
                for s in 0..count / 2 {
                    self.rm(0, false, 0x0f11, s as Reg, at(half * count / 2 + s), false);
                }
            }
            return;
        }
        // All loads come before a register changes.
        self.place();
        (0..parts).for_each(|s| self.load_vector(s as Reg, 16, at(s)));
        let to: Vec<Reg> = (0..count).map(|s| self.hold_vector((first + s) % 32, false)).collect();
        // The elements of one register next to each other.
        if size < part {
            let last = to[to.len() - 1];
            self.mask(
                last,
                shuffle(|n| Some((n % part / size * count + n / part) * size + n % size)),
            );
            (0..parts).for_each(|s| self.shuffle_by(s as Reg, last));
        }
        match (count, q) {
            (2, true) => {
                self.three(0x66, 0x6c, to[0], 0, 1);
                self.three(0x66, 0x6d, to[1], 0, 1);
            }
            (_, true) if scale == 3 => {
                for (two, from) in to.chunks(2).zip(0..) {
                    self.three(0x66, 0x6c, two[0], from, from + 2);
                    self.three(0x66, 0x6d, two[1], from, from + 2);
                }
            }
            (_, true) => {
                self.three(0x66, 0x62, to[0], 0, 1);
                self.three(0x66, 0x6a, to[1], 0, 1);
                self.three(0x66, 0x62, to[2], 2, 3);
                self.three(0x66, 0x6a, to[3], 2, 3);
                self.three(0x66, 0x6c, 0, to[0], to[2]);
                self.three(0x66, 0x6d, 1, to[0], to[2]);
                self.three(0x66, 0x6c, to[2], to[1], to[3]);
                self.three(0x66, 0x6d, to[3], to[1], to[3]);
                self.sse(0, false, 0x0f28, to[0], 0);
                self.sse(0, false, 0x0f28, to[1], 1);
            }
            _ => {
                if count == 4 {
                    self.three(0x66, 0x6a, 2, 0, 1);
                    self.three(0x66, 0x62, 0, 0, 1);
                }
                for (two, from) in to.chunks(2).zip([0, 2]) {
                    self.sse(0xf3, false, 0x0f7e, two[0], from);
                    self.code.extend([0x66, 0x0f, 0x73, 0xd8 | from, 8]); // PSRLDQ
                    self.sse(0, false, 0x0f28, two[1], from);
                }
            }
        }
        for (reg, s) in to.into_iter().zip(0..) {
            self.is_now(reg, (first + s) % 32, if q { 16 } else { 8 });
        }
    }

    /// LD3 and ST3 of whole registers (24 bytes for Q=0, 48 bytes for Q=1).
    fn interleaved_three(&mut self, word: u32, base: Reg) {
        const EMPTY_MASK: (u64, u64) = (0x8080_8080_8080_8080, 0x8080_8080_8080_8080);
        let (first, scale) = (bits(word, 0, 5), bits(word, 10, 2));
        let (load, q) = (bit(word, 22), bit(word, 30));
        let whole: u32 = if q { 16 } else { 8 };
        let size: u32 = 1 << scale;
        let total = 3 * whole;
        let chunks: u32 = if q { 3 } else { 2 };
        let mem = self.resolve_guest(base, 0, total, !load);
        let at = |c: u32| Address { offset: 16 * c as i32, ..mem };
        if !load {
            let from: [Reg; 3] =
                std::array::from_fn(|s| self.hold_vector((first + s as u32) % 32, true));
            for c in 0..chunks {
                let chunk_bytes = if !q && c == 1 { 8 } else { 16 };
                let mut started = false;
                for (s, &src_reg) in from.iter().enumerate() {
                    let mask = shuffle(|n| {
                        if n >= chunk_bytes {
                            return None;
                        }
                        let m = c * 16 + n;
                        let elem = m / size;
                        (elem % 3 == s as u32).then_some((elem / 3) * size + (m % size))
                    });
                    if mask == EMPTY_MASK {
                        continue;
                    }
                    self.mask(1, mask);
                    if !started {
                        self.vpshufb(0, src_reg, 1);
                        started = true;
                    } else {
                        self.vpshufb(1, src_reg, 1);
                        self.three(0x66, 0xeb, 0, 0, 1);
                    }
                }
                self.place();
                if chunk_bytes == 16 {
                    self.rm(0, false, 0x0f11, 0, at(c), false);
                } else {
                    self.rm(0x66, false, 0x0fd6, 0, at(c), false);
                }
            }
            return;
        }
        // All loads come before a register changes.
        self.place();
        if q {
            (0..3).for_each(|c| self.load_vector(c as Reg, 16, at(c)));
        } else {
            self.load_vector(0, 16, at(0));
            self.load_vector(1, 8, at(1));
        }
        let to: [Reg; 3] =
            std::array::from_fn(|s| self.hold_vector((first + s as u32) % 32, false));
        for (s, &dst_reg) in to.iter().enumerate() {
            let mut started = false;
            for c in 0..chunks {
                let mask = shuffle(|n| {
                    if n >= whole {
                        return None;
                    }
                    let src = ((n / size) * 3 + s as u32) * size + (n % size);
                    (src / 16 == c).then_some(src % 16)
                });
                if mask == EMPTY_MASK {
                    continue;
                }
                self.mask(3, mask);
                if !started {
                    self.vpshufb(dst_reg, c as Reg, 3);
                    started = true;
                } else {
                    self.vpshufb(3, c as Reg, 3);
                    self.three(0x66, 0xeb, dst_reg, dst_reg, 3);
                }
            }
            self.is_now(dst_reg, (first + s as u32) % 32, whole);
        }
    }

    /// LD1 to LD4 and ST1 to ST4 of whole registers and elements.
    fn structure(&mut self, op: Op, word: u32) {
        let (first, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let (load, q) = (bit(word, 22), bit(word, 30));
        let total = structure_size(op, word);
        let base = self.base(n);
        // Before anything is in RAX.
        let change = (bit(word, 23) && m != 31).then(|| self.x(m, RAX));
        let register = |s: u32| (first + s) % 32;
        if op == Op::Structures && bits(word, 12, 4) & 2 == 0 {
            match bits(word, 12, 4) {
                0b0000 => self.interleaved(word, base, 4),
                0b0100 => self.interleaved_three(word, base),
                _ => self.interleaved(word, base, 2),
            }
        } else if op == Op::Structures {
            let size = if q { 16 } else { 8 };
            let count = total / size;
            let mem = self.resolve_guest(base, 0, total, !load);
            let at = |s: u32| Address { offset: (s * size) as i32, ..mem };
            if load {
                // All loads come before a register changes.
                self.place();
                (0..count).for_each(|s| self.load_vector(s as Reg, size, at(s)));
                (0..count).for_each(|s| self.set_v(register(s), s as Reg));
            } else {
                (0..count).for_each(|s| self.get(s as Reg, register(s), 0, size));
                self.place();
                for s in 0..count {
                    let (prefix, opcode) = if q { (0, 0x0f11) } else { (0x66, 0x0fd6) };
                    self.rm(prefix, false, opcode, s as Reg, at(s), false);
                }
            }
        } else {
            let scale = element_scale(word);
            let size = 1 << scale;
            let count = total / size;
            let place = (u32::from(q) << 3 | bits(word, 10, 3)) >> scale << scale;
            let replicate = bits(word, 14, 2) == 3;
            let (wide, opcode) =
                [(false, 0x0fb6), (false, 0x0fb7), (false, 0x8b), (true, 0x8b)][scale as usize];
            let (prefix, store) = [(0, 0x88), (0x66, 0x89), (0, 0x89), (0, 0x89)][scale as usize];
            let mem = self.resolve_guest(base, 0, total, !load);
            let at = |s: u32| Address { offset: (s * size) as i32, ..mem };
            for s in 0..count {
                if load {
                    self.place();
                    self.rm(0, wide, opcode, RAX, at(s), false);
                    self.xmm_from(s as Reg, RAX);
                } else {
                    self.take_lane(RAX, register(s), place, scale);
                    self.place();
                    self.rm(prefix, wide, store, RAX, at(s), false);
                }
            }
            for s in (0..count).filter(|_| load) {
                // All loads come before a register changes.
                if replicate {
                    let to = self.hold_vector(register(s), false);
                    // VPBROADCASTB, VPBROADCASTW, VPBROADCASTD and VPBROADCASTQ
                    self.vex(false, 1, 2, to, s as Reg, 0);
                    self.byte([0x78, 0x79, 0x58, 0x59][scale as usize]);
                    self.byte(0xc0 | (to & 7) << 3 | s as Reg);
                    self.only(if q { 16 } else { 8 }, to);
                    self.is_now(to, register(s), if q { 16 } else { 8 });
                } else {
                    self.sse(0x66, true, 0x0f7e, s as Reg, RAX);
                    self.put_lane(register(s), place, scale, RAX);
                }
            }
        }
        if let Some(change) = change {
            let to = self.result_or_sp(n);
            self.lea(true, to, super::Address { base, index: Some((change, 0)), offset: 0 });
        } else if bit(word, 23) {
            self.move_base(n, base, total as i32);
        }
    }
}
