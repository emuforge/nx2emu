//! Vector registers and floating point. V registers stay in the thread's context, and XMM0 to XMM3 are only used inside of
//! an instruction.
//!
//! The host's MXCSR is set for the guest's FPCR, and its flags become those of FPSR when generated code returns. Three
//! results are for the interpreter: NaN, as the hosts' choices differ, infinity of an infinite operand, which [`Block::check_number`] explains, and
//! the smallest normal number, where it depends on the processor whether that was an underflow. The interpreter's function is then called without leaving the block.

use std::mem::offset_of;

use nx2_cpu::{Op, ThreadContext};

use super::{
    Address, Block, CC_ALWAYS, Cold, Flags, HeldVector, POOL, RAX, RCX, RDX, Reg, VECTORS,
    WORD_NUMBERS, bit, bits, integer, sign_extend,
};

/// A number's format, for scalars and lanes.
#[derive(Clone, Copy, PartialEq)]
enum Format {
    Single,
    Double,
}
use Format::{Double, Single};

impl Format {
    /// The prefix of the host's scalar instructions.
    fn scalar(self) -> u8 {
        if self == Double { 0xf2 } else { 0xf3 }
    }

    /// The prefix of the host's vector instructions.
    fn size(self) -> u32 {
        if self == Double { 8 } else { 4 }
    }

    fn vector(self) -> u8 {
        if self == Double { 0x66 } else { 0 }
    }
}

/// The host's conditions, for [`Block::give_up`].
const NOT_BELOW: u8 = 3;
const EQUAL: u8 = 4;
pub(super) const NOT_EQUAL: u8 = 5;
const ABOVE_OR_EQUAL: u8 = 3;
const ABOVE: u8 = 7;
const NEGATIVE: u8 = 8;
const PARITY: u8 = 10;

/// Which vector instructions are translated.
pub fn can(op: Op, word: u32) -> bool {
    use Op::{
        CvtfFixed, CvtfInt, FabsScalar, FaddScalar, Fcmp, Fcsel, Fcvt, FcvtFixed, FcvtInt,
        FdivScalar, FmaddScalar, FmaxScalar, FmaxnmScalar, FminScalar, FminnmScalar, FmovGen,
        FmovImm, FmovReg, FmulScalar, FnegScalar, FnmulScalar, FrintScalar, FsqrtScalar,
        FsubScalar,
    };
    let half = bits(word, 22, 2) == 3;
    match op {
        Op::LdStSimdIndexed
        | Op::LdStSimdReg
        | Op::LdStSimdUnscaled
        | Op::LdStSimdUnsigned
        | Op::ModifiedImm
        | Op::InsGeneral
        | Op::InsElement
        | Op::Umov
        | Op::DupScalar => true,
        Op::PairSimd => !(bit(word, 22) && bits(word, 0, 5) == bits(word, 10, 5)),
        FmovReg
        | FabsScalar
        | FnegScalar
        | FaddScalar
        | FsubScalar
        | FmulScalar
        | FdivScalar
        | FnmulScalar
        | FsqrtScalar
        | FmaddScalar
        | Fcmp
        | Op::Fccmp
        | Fcsel
        | FmovImm
        | FmovGen
        | FmaxScalar
        | FminScalar
        | FmaxnmScalar
        | FminnmScalar
        | CvtfFixed
        | Fcvt
        | FrintScalar => true,
        FcvtFixed | CvtfInt | FcvtInt => !half,
        // Single, double, and half (scalar and vector, signed and unsigned).
        Op::Cvtf => true,
        // Single and double vector/scalar fixed-point conversions.
        Op::CvtfFixedVector | Op::FcvtFixedVector => bits(word, 16, 7) >= 32,
        Op::Fadd
        | Op::Fsub
        | Op::Fmul
        | Op::Fdiv
        | Op::Fmax
        | Op::Fmin
        | Op::Fmaxnm
        | Op::Fminnm
        | Op::FmulElement
        | Op::Fmla
        | Op::Fmls
        | Op::FmlaFmlsElement
        | Op::Fmulx
        | Op::FmulxElement
        | Op::Fcmeq
        | Op::Fcmge
        | Op::Fcmgt
        | Op::Facge
        | Op::Facgt
        | Op::Fabs
        | Op::Fneg
        | Op::Fsqrt
        | Op::FcmgtZero
        | Op::FcmgeZero
        | Op::FcmeqZero
        | Op::FcmleZero
        | Op::FcmltZero
        | Op::Fcvtl
        | Op::Fcvtn
        | Op::FaddpScalar
        | Op::FmaxpScalar
        | Op::FmaxnmpScalar
        | Op::FmaxAcross
        | Op::FmaxnmAcross
        | Op::FaddPair
        | Op::FmaxPair
        | Op::FminPair
        | Op::FmaxnmPair
        | Op::FminnmPair
        | Op::Fabd
        | Op::Frintn
        | Op::Frintp
        | Op::Frintm
        | Op::Frintz
        | Op::Frinta
        | Op::Frintx
        | Op::Frinti
        | Op::Fcvtzs
        | Op::Fcvtns
        | Op::Fcvtps
        | Op::Fcvtms
        | Op::Fcvtas => true,
        Op::Frsqrte | Op::Frecpe => !bit(word, 20),
        Op::Frsqrts | Op::Frecps => bit(word, 21),
        _ => integer::can(op, word),
    }
}

/// FMOV's number.
fn constant(double: bool, byte: u32) -> u64 {
    let (sign, exponent) = (u64::from(byte >> 7), i64::from(byte >> 4 & 7));
    let exponent = if exponent & 4 != 0 { exponent - 7 } else { exponent + 1 };
    let (size, fraction, bias) = if double { (64, 52, 1023) } else { (32, 23, 127) };
    sign << (size - 1)
        | ((exponent + bias) as u64) << fraction
        | u64::from(byte & 15) << (fraction - 4)
}

/// The number of MOVI, MVNI, ORR, BIC and FMOV for vectors.
fn modified_immediate(word: u32) -> u64 {
    let byte = u64::from(bits(word, 16, 3) << 5 | bits(word, 5, 5));
    let (mode, op) = (bits(word, 12, 4), bit(word, 29));
    let twice = |v: u64| v | v << 32;
    let four = |v: u64| twice(v | v << 16);
    let float = |copies: u32, rest: u32| {
        let exponent = byte >> 6 & 1;
        let upper = (exponent ^ 1) << copies | (exponent * ((1 << copies) - 1));
        ((byte >> 7) << (copies + 1) | upper) << (6 + rest) | (byte & 0x3f) << rest
    };
    let value = match mode {
        0..=7 => twice(byte << (8 * (mode >> 1))),
        8..=11 => four(byte << (8 * (mode >> 1 & 1))),
        12 => twice(byte << 8 | 0xff),
        13 => twice(byte << 16 | 0xffff),
        14 if op => (0..8).filter(|n| byte >> n & 1 == 1).map(|n| 0xff << (8 * n)).sum(),
        14 => four(byte | byte << 8),
        _ if bit(word, 11) => four(float(2, 6)),
        _ if op => float(8, 48),
        _ => twice(float(5, 19)),
    };
    if op && mode < 14 { !value } else { value }
}

/// The registers with the operands of arithmetic that can be looked at before it is done.
pub fn operands(op: Op, word: u32) -> Option<Vec<u32>> {
    let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
    Some(match op {
        Op::Fcmp if bit(word, 3) => vec![n],
        Op::FmaddScalar => vec![n, m, bits(word, 10, 5)],
        Op::Fmla | Op::Fmls | Op::FmlaFmlsElement => vec![n, m, d],
        Op::FaddScalar
        | Op::FsubScalar
        | Op::FmulScalar
        | Op::FnmulScalar
        | Op::FdivScalar
        | Op::Fcmp
        | Op::Fccmp
        | Op::Fadd
        | Op::Fsub
        | Op::Fmul
        | Op::FmulElement
        | Op::Fdiv
        | Op::Fabd
        | Op::Fcmeq
        | Op::Fcmge
        | Op::Fcmgt
        | Op::Facge
        | Op::Facgt => vec![n, m],
        _ => return None,
    })
}

impl Block {
    pub(super) fn fpsr() -> Address {
        Self::context(offset_of!(ThreadContext, fpsr))
    }

    /// Vn in the context.
    pub(super) fn v(n: u32) -> Address {
        Self::context(offset_of!(ThreadContext, v) + 16 * n as usize)
    }

    /// An SSE instruction with two registers.
    pub(super) fn sse(&mut self, prefix: u8, wide: bool, opcode: u32, reg: Reg, rm: Reg) {
        self.opcode(prefix, wide, opcode, reg, 0, rm, false);
        self.byte(0xc0 | (reg & 7) << 3 | rm & 7);
    }

    /// Loads the low 4, 8 or 16 bytes, and zeros above them.
    pub(super) fn load_vector(&mut self, to: Reg, size: u32, from: Address) {
        match size {
            4 => self.rm(0xf3, false, 0x0f10, to, from, false),
            8 => self.rm(0xf3, false, 0x0f7e, to, from, false),
            _ => self.rm(0, false, 0x0f10, to, from, false),
        }
    }

    /// The host's register for Vn, whose value is there when `load` is set.
    pub(super) fn hold_vector(&mut self, guest: u32, load: bool) -> Reg {
        let same = |held: &HeldVector| held.guest == guest;
        let found = VECTORS
            .into_iter()
            .find(|&reg| self.held.vectors[reg as usize].as_ref().is_some_and(same));
        let reg = found.unwrap_or_else(|| {
            let locked = self.pinned_vectors | self.fixed_vector_regs;
            let free = VECTORS.into_iter().filter(|&reg| locked >> reg & 1 == 0);
            let eviction_key = |&reg: &Reg| match self.held.vectors[reg as usize] {
                None => (0u8, 0u8, 0usize),
                Some(held) => {
                    let dead = !self.fixed
                        && (self
                            .last_vec_mention
                            .get(held.guest as usize)
                            .copied()
                            .unwrap_or(u8::MAX) as usize)
                            <= self.now;
                    if dead { (1, u8::from(held.changed), held.used) } else { (2, 0, held.used) }
                }
            };
            let reg = free.min_by_key(eviction_key).expect("no instruction needs this many");
            self.write_vector_back(reg);
            self.held.vectors[reg as usize] = None;
            if load {
                self.load_vector(reg, 16, Self::v(guest));
                self.held.vectors[reg as usize] =
                    Some(HeldVector { guest, changed: false, used: 0, size: 16 });
            }
            if self.in_arithmetic {
                self.can_be_given_up();
            }
            reg
        });
        self.pinned_vectors |= 1 << reg;
        self.used.vectors.0 |= 1 << guest;
        self.used.vec_hits[guest as usize] = self.used.vec_hits[guest as usize].saturating_add(1);
        if let Some(held) = &mut self.held.vectors[reg as usize] {
            held.used = self.now + 1;
        }
        reg
    }

    /// The host's `reg` is Vn from now on, with zeros above `size` bytes.
    pub(super) fn is_now(&mut self, reg: Reg, guest: u32, size: u32) {
        self.used.vectors.1 |= 1 << guest;
        self.held.vectors[reg as usize] =
            Some(HeldVector { guest, changed: true, used: self.now + 1, size });
    }

    pub(super) fn write_vector_back(&mut self, reg: Reg) {
        if let Some(HeldVector { guest, changed: true, .. }) = self.held.vectors[reg as usize] {
            self.rm(0, false, 0x0f11, reg, Self::v(guest), false);
        }
    }

    /// Vd is all of XMM`from`.
    pub(super) fn set_v(&mut self, d: u32, from: Reg) {
        self.set_number(d, from, 16);
    }

    /// The same, where all is zero above `size` bytes.
    fn set_number(&mut self, d: u32, from: Reg, size: u32) {
        self.in_arithmetic = false;
        if from < 4 {
            self.pinned_vectors = 0;
        }
        let reg = self.hold_vector(d, false);
        self.sse(0, false, 0x0f28, reg, from);
        self.is_now(reg, d, size);
    }

    /// Bytes `at` and on of Vn: 4, 8 or 16, and zeros above them.
    pub(super) fn get(&mut self, to: Reg, n: u32, at: u32, size: u32) {
        let from = self.hold_vector(n, true);
        let known = self.held.vectors[from as usize].map_or(16, |held| held.size);
        match (at, size) {
            (0, _) if known <= size => self.sse(0, false, 0x0f28, to, from),
            (0, 8) => self.sse(0xf3, false, 0x0f7e, to, from),
            (_, 4) => self.sse_3a(false, 0x21, to, from, (at / 4) << 6 | 0xe), // INSERTPS
            _ => {
                self.sse(0, false, 0x0f28, to, from);
                self.code.extend([0x66, 0x0f, 0x73, 0xd8 | to, at as u8]); // PSRLDQ
            }
        }
    }

    /// An SSE instruction of the map 0x0f3a.
    pub(super) fn sse_3a(&mut self, wide: bool, opcode: u8, reg: Reg, rm: Reg, number: u32) {
        self.byte(0x66);
        let rex = 0x40 | u8::from(wide) << 3 | (reg >> 3) << 2 | rm >> 3;
        self.code.extend((rex != 0x40).then_some(rex));
        let last = 0xc0 | (reg & 7) << 3 | rm & 7;
        self.code.extend([0x0f, 0x3a, opcode, last, number as u8]);
    }

    /// The lane of 1 << `scale` bytes at byte `at` of Vn, with zeros above it.
    pub(super) fn take_lane(&mut self, to: Reg, n: u32, at: u32, scale: u32) {
        let from = self.hold_vector(n, true);
        let number = at >> scale;
        match scale {
            0 => self.sse_3a(false, 0x14, from, to, number), // PEXTRB
            1 => self.sse_3a(false, 0x15, from, to, number), // PEXTRW
            _ if at == 0 => self.sse(0x66, scale == 3, 0x0f7e, from, to),
            _ => self.sse_3a(scale == 3, 0x16, from, to, number), // PEXTRD and PEXTRQ
        }
    }

    /// Changes only that lane of Vd.
    pub(super) fn put_lane(&mut self, d: u32, at: u32, scale: u32, from: Reg) {
        let to = self.hold_vector(d, true);
        let number = at >> scale;
        match scale {
            0 => self.sse_3a(false, 0x20, to, from, number), // PINSRB
            1 => {
                self.sse(0x66, false, 0x0fc4, to, from); // PINSRW
                self.byte(number as u8);
            }
            _ => self.sse_3a(scale == 3, 0x22, to, from, number), // PINSRD and PINSRQ
        }
        self.is_now(to, d, 16);
    }

    fn number_of(&mut self, to: Reg, n: u32, f: Format) {
        self.get(to, n, 0, f.size());
    }

    /// An access of 1 to 16 bytes at a checked address.
    pub(super) fn transfer_vector(
        &mut self,
        register: u32,
        size: u32,
        load: bool,
        address: Address,
    ) {
        let reg = self.hold_vector(register, !load);
        self.place();
        match (size, load) {
            (1 | 2, true) => {
                self.rm(0, false, if size == 1 { 0x0fb6 } else { 0x0fb7 }, RAX, address, false);
                self.sse(0x66, false, 0x0f6e, reg, RAX);
                self.is_now(reg, register, 4);
            }
            (_, true) => {
                self.load_vector(reg, size, address);
                self.is_now(reg, register, size);
            }
            (16, false) => self.rm(0, false, 0x0f11, reg, address, false),
            (8, false) => self.rm(0x66, false, 0x0fd6, reg, address, false),
            (4, false) => self.rm(0xf3, false, 0x0f11, reg, address, false),
            (_, false) => {
                self.sse(0x66, false, 0x0f7e, reg, RAX);
                let (prefix, opcode) = if size == 1 { (0, 0x88) } else { (0x66, 0x89) };
                self.rm(prefix, false, opcode, RAX, address, false);
            }
        }
    }

    /// Before arithmetic: the host's flags are free. What follows can have the interpreter do it with [`Block::give_up`], for
    /// as long as nothing of the guest has changed.
    fn arithmetic(&mut self, _op: Op, _word: u32) {
        self.clobber();
        self.in_arithmetic = true;
        self.can_be_given_up();
    }

    /// Notes what is held now, for when the instruction is given up, or the host stops at a small number.
    fn can_be_given_up(&mut self) {
        let first = self.given_up.is_empty() && self.found_small.is_none();
        assert!(first, "all operands are there before the first check");
        self.before = self.held;
        self.place();
    }

    /// Four times the same 32 bits. Changes RAX.
    fn four(&mut self, to: Reg, value: u64) {
        self.number(RAX, value | value << 32);
        self.xmm_from(to, RAX);
        self.sse(0x66, false, 0x0f6c, to, to); // PUNPCKLQDQ
    }

    /// The interpreter does this instruction when the host's condition holds.
    fn give_up(&mut self, condition: u8) {
        self.code.extend([0x0f, 0x80 | condition, 0, 0, 0, 0]);
        self.given_up.push(self.here());
    }

    /// Goes to the interpreter when the number in XMM0 is NaN or the smallest normal one.
    /// When `reject_inf` is set, infinities also go to the interpreter. Changes RAX and RCX.
    fn check_number_inner(&mut self, f: Format, reject_inf: bool) {
        if self.around.fast_fp && !reject_inf {
            return;
        }
        let double = f == Double;
        self.sse(0x66, double, 0x0f7e, 0, RAX);
        self.rr(double, 0x03, RAX, RAX); // The sign goes.
        if !self.around.fast_fp {
            if double {
                self.rm(0, true, 0x3b, RAX, Self::table(WORD_NUMBERS + 13), false);
            } else {
                self.ri(false, 7, RAX, 0x0100_0000);
            }
            self.give_up(EQUAL);
        }
        if double {
            self.rm(0, true, 0x3b, RAX, Self::table(WORD_NUMBERS + 12), false);
        } else {
            self.ri(false, 7, RAX, 0xff00_0000_u32 as i32);
        }
        self.give_up(if reject_inf { ABOVE_OR_EQUAL } else { ABOVE });
        self.checked_result = self.here();
    }

    fn check_number(&mut self, f: Format) {
        self.check_number_inner(f, false);
    }

    /// The same for each number in XMM0. Changes XMM2 and XMM3.
    fn check_vector(&mut self, f: Format) {
        if self.around.fast_fp {
            return;
        }
        let double = f == Double;
        let first = WORD_NUMBERS + if double { 6 } else { 0 };
        self.with_table(1, 0xdb, 2, 0, first); // VPAND
        // VPCMPGTQ or VPCMPGTD (against +Inf, so only NaN matches), and VPCMPEQQ or VPCMPEQD
        let (map, greater, equal) = if double { (2, 0x37, 0x29) } else { (1, 0x66, 0x76) };
        self.with_table(map, greater, 3, 2, first + 2);
        self.with_table(map, equal, 2, 2, first + 4);
        self.sse(0x66, false, 0x0feb, 2, 3); // POR
        self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xd2]); // PTEST
        self.give_up(NOT_EQUAL);
        self.checked_result = self.here();
    }

    /// An AVX instruction for 128 bits, with two words of the core's table.
    fn with_table(&mut self, map: u8, opcode: u8, to: Reg, from: Reg, word: usize) {
        let offset = Self::table(word).offset;
        let short = i8::try_from(offset).ok();
        self.code.extend([
            0xc4,
            ((!to >> 3 & 1) << 7) | 0x40 | map,
            (!from & 15) << 3 | 1,
            opcode,
            (if short.is_some() { 0x47 } else { 0x87 }) | (to & 7) << 3,
        ]);
        if let Some(disp) = short {
            self.byte(disp as u8);
        } else {
            self.code.extend(offset.to_le_bytes());
        }
    }

    /// FMA of three registers: `a` changes. `opcode` is for the form 231.
    fn fused(&mut self, wide: bool, opcode: u8, a: Reg, b: Reg, c: Reg) {
        self.vex(wide, 1, 2, a, c, b);
        self.byte(opcode);
        self.byte(0xc0 | (a & 7) << 3 | c & 7);
    }

    /// An AVX instruction with a register of its own for the result. A number alone has the rest of its register from `a`.
    pub(super) fn three(&mut self, prefix: u8, opcode: u8, to: Reg, a: Reg, b: Reg) {
        let prefix = match prefix {
            0x66 => 1,
            0xf3 => 2,
            0xf2 => 3,
            _ => 0,
        };
        self.vex(false, prefix, 1, to, b, a);
        self.byte(opcode);
        self.byte(0xc0 | (to & 7) << 3 | b & 7);
    }

    /// A register that has the low `size` bytes of Vn, and zeros above them if `alone`: that of Vn itself, or `scratch`. It
    /// is only for reading.
    pub(super) fn read(&mut self, scratch: Reg, n: u32, size: u32, alone: bool) -> Reg {
        let reg = self.hold_vector(n, true);
        let known = self.held.vectors[reg as usize].map_or(16, |held| held.size);
        if !alone || known <= size || size == 16 {
            return reg;
        }
        self.get(scratch, n, 0, size);
        scratch
    }

    /// Does one instruction, or lets the interpreter do it.
    pub(super) fn vector_instruction(&mut self, op: Op, word: u32) {
        if !can(op, word) {
            self.clobber();
            self.write_all_back();
            self.written();
            self.outside(op, word);
            let d = bits(word, 0, 5);
            self.reload(d);
            self.flags = Flags::Memory;
            self.checked &= !(1 << d);
            self.known[d as usize] = None;
            return;
        }
        self.translated(op, word);
        self.in_arithmetic = false;
        let small = self.found_small.take();
        if small.is_some() || !self.given_up.is_empty() {
            let from = std::mem::take(&mut self.given_up);
            let back = self.here();
            let half = match op {
                Op::Fadd
                | Op::Fsub
                | Op::Fmul
                | Op::Fdiv
                | Op::Fabd
                | Op::Fmax
                | Op::Fmin
                | Op::Fmaxnm
                | Op::Fminnm => !bit(word, 21),
                Op::FmulElement => !bit(word, 23),
                Op::Fsqrt => bit(word, 20),
                _ => bits(word, 22, 2) == 3,
            };
            let fast_nan = (!half
                && matches!(
                    op,
                    Op::FaddScalar
                        | Op::FsubScalar
                        | Op::FmulScalar
                        | Op::FnmulScalar
                        | Op::FsqrtScalar
                        | Op::Fadd
                        | Op::Fsub
                        | Op::Fmul
                        | Op::FmulElement
                        | Op::Fdiv
                        | Op::Fsqrt
                        | Op::Fabd
                        | Op::Fmax
                        | Op::Fmin
                        | Op::Fmaxnm
                        | Op::Fminnm
                ))
            .then_some(self.checked_result);
            let (before, after) = (self.before, self.held);
            self.cold.push(Cold { small, fast_nan, from, back, before, after, op, word });
        }
    }

    /// Calls the interpreter's function for one instruction. Its operands are in the context, and so is the result.
    fn outside(&mut self, op: Op, word: u32) {
        self.number(RDX, op as u64);
        self.number(RCX, word.into());
        self.byte(0xe8); // CALL
        self.distance(self.around.outside);
    }

    /// Loads Xd and Vd, whichever is held.
    fn reload(&mut self, d: u32) {
        for reg in POOL {
            if self.held.general[reg as usize].is_some_and(|held| held.guest == d) {
                self.rm(0, true, 0x8b, reg, Self::slot(d as usize), false);
            }
        }
        for reg in VECTORS {
            if let Some(held) = &mut self.held.vectors[reg as usize]
                && held.guest == d
            {
                held.size = 16;
                self.load_vector(reg, 16, Self::v(d));
            }
        }
    }

    /// What is seldom needed: the instructions that were given up.
    pub(super) fn cold_code(&mut self) {
        for cold in std::mem::take(&mut self.cold) {
            cold.from.iter().for_each(|&from| self.arrive(from));
            let word = cold.word;
            let operands = [
                bits(word, 0, 5),
                bits(word, 5, 5),
                bits(word, 10, 5),
                bits(word, 16, 5),
                bits(word, 16, 5) & 15,
            ];
            let (before, after) = (cold.before, cold.after);
            self.held = before;
            if let Some(back) = cold.fast_nan {
                if matches!(cold.op, Op::Fmax | Op::Fmin | Op::Fmaxnm | Op::Fminnm) {
                    self.allow_extreme_nan(cold.op, word, back);
                } else {
                    self.allow_nan(cold.op, word, back);
                }
            }
            cold.small.into_iter().for_each(|from| self.arrive(from));
            // The operands, and what is held no more behind the instruction.
            for reg in POOL {
                let n = reg as usize;
                let guest = before.general[n].map(|held| held.guest);
                let stays = guest == after.general[n].map(|held| held.guest);
                if !stays || guest.is_some_and(|guest| operands.contains(&guest)) {
                    self.write_back(reg);
                }
            }
            for reg in VECTORS {
                let n = reg as usize;
                let guest = before.vectors[n].map(|held| held.guest);
                let stays = guest == after.vectors[n].map(|held| held.guest);
                if !stays || guest.is_some_and(|guest| operands.contains(&guest)) {
                    self.write_vector_back(reg);
                }
            }
            self.outside(cold.op, word);
            self.held = after;
            self.reload(bits(word, 0, 5));
            self.byte(0xe9);
            self.distance(cold.back);
        }
    }

    fn translated(&mut self, op: Op, word: u32) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let f = if bit(word, 22) { Double } else { Single };
        let q = bit(word, 30);
        match op {
            Op::LdStSimdIndexed
            | Op::LdStSimdReg
            | Op::LdStSimdUnscaled
            | Op::LdStSimdUnsigned
            | Op::PairSimd => self.vector_memory(op, word),
            Op::FmovReg => {
                if bits(word, 22, 2) == 3 {
                    self.take_lane(RAX, n, 0, 1);
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                    self.set_number(d, 0, 4);
                } else {
                    let from = self.hold_vector(n, true);
                    let known = self.held.vectors[from as usize].map_or(16, |h| h.size);
                    let to = self.hold_vector(d, false);
                    if to != from || known > f.size() {
                        self.get(to, n, 0, f.size());
                    }
                    self.is_now(to, d, f.size());
                }
            }
            Op::FabsScalar if bits(word, 22, 2) != 3 => {
                let a = self.read(0, n, f.size(), true);
                let to = self.hold_vector(d, false);
                self.with_table(1, 0xdb, to, a, WORD_NUMBERS + if f == Double { 6 } else { 0 }); // VPAND
                self.is_now(to, d, f.size());
            }
            Op::FnegScalar if bits(word, 22, 2) != 3 => {
                let a = self.read(0, n, f.size(), true);
                let to = self.hold_vector(d, false);
                self.with_table(1, 0xef, to, a, WORD_NUMBERS + if f == Double { 20 } else { 18 }); // VPXOR
                self.is_now(to, d, f.size());
            }
            Op::FabsScalar | Op::FnegScalar => {
                self.clobber();
                self.take_lane(RAX, n, 0, 1);
                self.opcode(0, false, 0x0fba, 0, 0, RAX, false);
                self.byte(if op == Op::FabsScalar { 0xf0 } else { 0xf8 } | RAX);
                self.byte(15);
                self.sse(0x66, false, 0x0f6e, 0, RAX);
                self.set_number(d, 0, 4);
            }
            Op::FmovImm => {
                if bits(word, 22, 2) == 3 {
                    let byte = bits(word, 13, 8);
                    let (sign, exp) = (u64::from(byte >> 7), i64::from(byte >> 4 & 7));
                    let exp = if exp & 4 != 0 { exp - 7 } else { exp + 1 };
                    let val = sign << 15 | ((exp + 15) as u64) << 10 | u64::from(byte & 15) << 6;
                    self.number(RAX, val);
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                    self.set_number(d, 0, 4);
                } else {
                    self.number(RAX, constant(f == Double, bits(word, 13, 8)));
                    let to = self.hold_vector(d, false);
                    self.sse(0x66, true, 0x0f6e, to, RAX);
                    self.is_now(to, d, f.size());
                }
            }
            Op::FmovGen => {
                let kind = bits(word, 22, 2);
                if kind == 3 {
                    if !bit(word, 16) {
                        let to = self.result(d);
                        self.take_lane(to, n, 0, 1);
                        return;
                    }
                    let from = self.x(n, RAX);
                    self.rr(false, 0x0fb7, RAX, from); // MOVZX EAX, r16
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                    self.set_number(d, 0, 4);
                    return;
                }
                let (upper, wide) = (kind == 2, bit(word, 31));
                let (at, scale) = (if upper { 8 } else { 0 }, if wide { 3 } else { 2 });
                if !bit(word, 16) {
                    let to = self.result(d);
                    self.take_lane(to, n, at, scale);
                    return;
                }
                let from = self.x(n, RAX);
                if upper {
                    self.put_lane(d, 8, 3, from);
                } else {
                    let to = self.hold_vector(d, false);
                    self.sse(0x66, wide, 0x0f6e, to, from);
                    self.is_now(to, d, if wide { 8 } else { 4 });
                }
            }
            Op::ModifiedImm => {
                let mode = bits(word, 12, 4);
                let imm = modified_immediate(word);
                if mode < 12 && mode & 1 == 1 {
                    // ORR and BIC
                    self.number(RAX, imm);
                    self.sse(0x66, true, 0x0f6e, 0, RAX);
                    if q {
                        self.sse(0x66, false, 0x0f6c, 0, 0); // PUNPCKLQDQ
                    }
                    self.get(1, d, 0, if q { 16 } else { 8 });
                    self.sse(0x66, false, if bit(word, 29) { 0x0fdb } else { 0x0feb }, 0, 1);
                    self.set_v(d, 0);
                } else {
                    let to = self.hold_vector(d, false);
                    if imm == 0 {
                        self.sse(0x66, false, 0x0fef, to, to); // PXOR to, to
                    } else {
                        self.number(RAX, imm);
                        self.sse(0x66, true, 0x0f6e, to, RAX);
                        if q {
                            self.sse(0x66, false, 0x0f6c, to, to); // PUNPCKLQDQ
                        }
                    }
                    self.is_now(to, d, if q { 16 } else { 8 });
                }
            }
            Op::InsGeneral | Op::InsElement | Op::Umov | Op::DupScalar => self.element(op, word),
            Op::Fcsel => {
                // Both before the jump, as what is held has to be the same on both ways.
                let vn = self.hold_vector(n, true);
                let vm = self.hold_vector(m, true);
                if bits(word, 22, 2) == 3 {
                    let holds = self.condition(bits(word, 12, 4));
                    self.take_lane(RAX, m, 0, 1);
                    let start = self.code.len() + 2;
                    if holds != CC_ALWAYS {
                        self.code.extend([0x70 | holds ^ 1, 0]);
                    }
                    self.take_lane(RAX, n, 0, 1);
                    if holds != CC_ALWAYS {
                        self.code[start - 1] = (self.code.len() - start) as u8;
                    }
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                    self.set_number(d, 0, 4);
                    return;
                }
                let known_n = self.held.vectors[vn as usize].map_or(16, |h| h.size);
                let known_m = self.held.vectors[vm as usize].map_or(16, |h| h.size);
                let to = self.hold_vector(d, false);
                let holds = self.condition(bits(word, 12, 4));
                let size = f.size();
                if holds == CC_ALWAYS {
                    if to != vn || known_n > size {
                        self.get(to, n, 0, size);
                    }
                } else if to == vn {
                    if known_n > size {
                        self.get(to, n, 0, size);
                    }
                    let start = self.code.len() + 2;
                    self.code.extend([0x70 | holds, 0]);
                    self.get(to, m, 0, size);
                    self.code[start - 1] = (self.code.len() - start) as u8;
                } else if to == vm {
                    if known_m > size {
                        self.get(to, m, 0, size);
                    }
                    let start = self.code.len() + 2;
                    self.code.extend([0x70 | holds ^ 1, 0]);
                    self.get(to, n, 0, size);
                    self.code[start - 1] = (self.code.len() - start) as u8;
                } else {
                    self.get(to, m, 0, size);
                    let start = self.code.len() + 2;
                    self.code.extend([0x70 | holds ^ 1, 0]);
                    self.get(to, n, 0, size);
                    self.code[start - 1] = (self.code.len() - start) as u8;
                }
                self.is_now(to, d, size);
            }
            Op::Fcmp => {
                let half = bits(word, 22, 2) == 3;
                if half || !self.around.fast_fp {
                    self.arithmetic(op, word);
                }
                if half {
                    self.compare_half(word);
                } else {
                    self.compare(word, f);
                }
                self.flags = Flags::Memory;
            }
            Op::Fccmp => {
                self.arithmetic(op, word);
                self.hold_vector(n, true);
                self.hold_vector(m, true);
                let half = bits(word, 22, 2) == 3;
                if half {
                    // Check FZ16|AHP before reading guest NZCV flags so TEST does not clobber them.
                    self.give_up_on_fpcr((1 << 19) | (1 << 26));
                }
                let holds = self.condition(bits(word, 12, 4));
                let mut skip_cmp = 0;
                if holds != CC_ALWAYS {
                    self.code.extend([0x0f, 0x80 | (holds ^ 1), 0, 0, 0, 0]);
                    skip_cmp = self.code.len();
                }
                if half {
                    self.compare_half_body(word & !8);
                } else {
                    self.compare(word & !8, f);
                }
                if holds != CC_ALWAYS {
                    self.code.extend([0xe9, 0, 0, 0, 0]);
                    let end = self.code.len();
                    self.arrive_local(skip_cmp);
                    self.number(RAX, Self::flag_bits(bits(word, 0, 4)));
                    self.store_flags(RAX);
                    self.arrive_local(end);
                }
                self.flags = Flags::Memory;
            }
            Op::Fabs | Op::Fneg => {
                let size = if q { 16 } else { 8 };
                if !bit(word, 20) {
                    let a = self.read(0, n, size, true);
                    let to = self.hold_vector(d, false);
                    if op == Op::Fabs {
                        self.with_table(
                            1,
                            0xdb,
                            to,
                            a,
                            WORD_NUMBERS + if f == Double { 6 } else { 0 },
                        );
                    } else {
                        self.with_table(
                            1,
                            0xef,
                            to,
                            a,
                            WORD_NUMBERS + if f == Double { 24 } else { 22 },
                        );
                        if !q {
                            self.sse(0xf3, false, 0x0f7e, to, to);
                        }
                    }
                    self.is_now(to, d, size);
                    return;
                }
                let one = 0x8000_8000_8000_8000;
                self.number(RAX, if op == Op::Fabs { !one } else { one });
                self.xmm_from(1, RAX);
                self.sse(0x66, false, 0x0f6c, 1, 1); // PUNPCKLQDQ
                self.get(0, n, 0, size);
                self.sse(0x66, false, if op == Op::Fabs { 0x0fdb } else { 0x0fef }, 0, 1);
                self.only(size, 0);
                self.set_v(d, 0);
            }
            _ if integer::can(op, word) => self.integer_instruction(op, word),
            _ => self.numbers(op, word, f),
        }
    }

    /// Compares Vn with Vm, or with zero when bit 3 is set, and writes the flags to the context.
    fn compare(&mut self, word: u32, f: Format) {
        let a = self.read(0, bits(word, 5, 5), f.size(), false);
        let b = if bit(word, 3) {
            self.sse(0, false, 0x0f57, 1, 1);
            1
        } else {
            self.read(1, bits(word, 16, 5), f.size(), false)
        };
        // COMISS and UCOMISS
        let opcode = if bit(word, 4) { 0x0f2f } else { 0x0f2e };
        self.sse(f.vector(), false, opcode, a, b);
        self.number(RAX, Self::flag_bits(2));
        // Equal, less and unordered, which has the flags of both others too.
        for (condition, flags) in [(4, 6), (2, 8), (10, 3)] {
            self.number(RCX, Self::flag_bits(flags));
            self.rr(false, 0x0f40 | condition, RAX, RCX); // CMOV
        }
        self.store_flags(RAX);
    }

    /// INS, UMOV and DUP of one element: moves of 1 to 8 bytes.
    fn element(&mut self, op: Op, word: u32) {
        let (d, n, place) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let scale = place.trailing_zeros();
        let at = (place >> (scale + 1)) << scale;
        let to_vector = matches!(op, Op::InsGeneral | Op::InsElement);
        let mut from = RAX;
        if op == Op::InsGeneral {
            from = self.x(n, RAX);
        } else {
            let at = if to_vector { bits(word, 11, 4) >> scale << scale } else { at };
            let to = if op == Op::Umov { self.result(d) } else { RAX };
            self.take_lane(to, n, at, scale);
        }
        if to_vector {
            self.put_lane(d, at, scale, from);
        } else if op == Op::DupScalar {
            self.sse(0x66, true, 0x0f6e, 0, RAX);
            self.set_number(d, 0, 8);
        }
    }

    fn vector_memory(&mut self, op: Op, word: u32) {
        let (register, n, load) = (bits(word, 0, 5), bits(word, 5, 5), bit(word, 22));
        let scale = bits(word, 23, 1) << 2 | bits(word, 30, 2);
        let size = 1 << scale;
        let imm9 = sign_extend(bits(word, 12, 9), 9) as i32;
        match op {
            Op::PairSimd => {
                let (size, mode) = (4 << bits(word, 30, 2), bits(word, 23, 2));
                let change = sign_extend(bits(word, 15, 7), 7) as i32 * size as i32;
                let second = bits(word, 10, 5);
                let base = (mode & 1 == 1 || !self.is_coalesced_follower()).then(|| self.base(n));
                let offset = if mode == 1 { 0 } else { change };
                let low = match self.coalesced_follower() {
                    Some(mem) => mem,
                    None => self.resolve_guest(
                        base.expect("non-follower has base"),
                        offset,
                        2 * size,
                        !load,
                    ),
                };
                let high = Address { offset: low.offset + size as i32, ..low };
                self.place();
                if load {
                    // `resolve_guest` already validated the full `2 * size` span, and `can()`
                    // guarantees `register != second`, so load directly into the destination XMMs.
                    let v1 = self.hold_vector(register, false);
                    self.load_vector(v1, size, low);
                    self.is_now(v1, register, size);
                    let v2 = self.hold_vector(second, false);
                    self.load_vector(v2, size, high);
                    self.is_now(v2, second, size);
                } else {
                    self.transfer_vector(register, size, false, low);
                    self.transfer_vector(second, size, false, high);
                }
                if mode & 1 == 1 {
                    self.move_base(n, base.expect("pair simd writeback has base"), change);
                }
            }
            Op::LdStSimdReg => {
                let by = if bit(word, 12) { scale } else { 0 };
                let base = self.x_or_sp(n);
                // An address of the host has no factor of 16.
                let before = if by == 4 { 4 } else { 0 };
                let index = self.extended(bits(word, 16, 5), bits(word, 13, 3), before, RCX);
                let index = Some((index, (by - before) as u8));
                self.lea(true, RDX, Address { base, index, offset: 0 });
                let mem = self.resolve_guest(RDX, 0, size, !load);
                self.transfer_vector(register, size, load, mem);
            }
            Op::LdStSimdUnsigned => {
                let offset = (bits(word, 10, 12) << scale) as i32;
                let mem = match self.coalesced_follower() {
                    Some(mem) => mem,
                    None => {
                        let base = self.base(n);
                        self.resolve_guest(base, offset, size, !load)
                    }
                };
                self.transfer_vector(register, size, load, mem);
            }
            _ => {
                let indexed = op == Op::LdStSimdIndexed;
                let base = (indexed || !self.is_coalesced_follower()).then(|| self.base(n));
                let offset = if !indexed || bit(word, 11) { imm9 } else { 0 };
                let mem = match self.coalesced_follower() {
                    Some(mem) => mem,
                    None => self.resolve_guest(
                        base.expect("non-follower has base"),
                        offset,
                        size,
                        !load,
                    ),
                };
                self.transfer_vector(register, size, load, mem);
                if indexed {
                    self.move_base(n, base.expect("indexed simd has base"), imm9);
                }
            }
        }
    }

    /// Arithmetic.
    fn numbers(&mut self, op: Op, word: u32, f: Format) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let (scalar, vector, wide) = (f.scalar(), f.vector(), f == Double);
        // Pure AVX/FMA3 f32/f64 ops under `fast_fp` never trap or touch host EFLAGS, so we can
        // skip `arithmetic()` (`save_flags` + `place`) and write directly to `Vd` without `XMM0`.
        let fast_fp_direct = self.around.fast_fp
            && match op {
                Op::FaddScalar
                | Op::FsubScalar
                | Op::FmulScalar
                | Op::FdivScalar
                | Op::FsqrtScalar
                | Op::FmaddScalar => bits(word, 22, 2) != 3,
                Op::Fcvt => bits(word, 22, 2) != 3 && bits(word, 15, 2) != 3,
                Op::CvtfInt => !(bit(word, 16) && bit(word, 31)),
                Op::Fadd | Op::Fsub | Op::Fmul | Op::Fdiv | Op::Fmla | Op::Fmls => {
                    bit(word, 21) && bit(word, 30)
                }
                Op::Fsqrt => !bit(word, 20) && bit(word, 30),
                Op::FmulElement | Op::FmlaFmlsElement => {
                    bit(word, 23) && !bit(word, 28) && bit(word, 30)
                }
                _ => false,
            };
        // First, so that `arithmetic` notes what is held.
        let general =
            (matches!(op, Op::CvtfInt | Op::CvtfFixed) && n != 31).then(|| self.x(n, RAX));
        if !fast_fp_direct {
            self.arithmetic(op, word);
        }
        match op {
            Op::FaddScalar | Op::FsubScalar | Op::FmulScalar | Op::FdivScalar if fast_fp_direct => {
                let a = self.read(0, n, f.size(), true);
                let b = self.read(1, m, f.size(), false);
                let opcode = match op {
                    Op::FaddScalar => 0x58,
                    Op::FsubScalar => 0x5c,
                    Op::FdivScalar => 0x5e,
                    _ => 0x59,
                };
                let to = self.hold_vector(d, false);
                self.three(scalar, opcode, to, a, b);
                self.is_now(to, d, f.size());
                return;
            }
            Op::FaddScalar | Op::FsubScalar | Op::FmulScalar | Op::FnmulScalar | Op::FdivScalar => {
                if bits(word, 22, 2) == 3 {
                    self.half_binary_scalar(op, n, m);
                    if op == Op::FnmulScalar {
                        self.sse(0x66, false, 0x0f7e, 0, RAX);
                        self.ri(false, 6, RAX, 0x8000);
                        self.sse(0x66, false, 0x0f6e, 0, RAX);
                    }
                    self.set_number(d, 0, 4);
                    return;
                }
                let a = self.read(0, n, f.size(), true);
                let b = self.read(1, m, f.size(), false);
                let opcode = match op {
                    Op::FaddScalar => 0x58,
                    Op::FsubScalar => 0x5c,
                    Op::FdivScalar => 0x5e,
                    _ => 0x59,
                };
                self.three(scalar, opcode, 0, a, b);
                self.check_number(f);
                if op == Op::FnmulScalar {
                    self.sse(0x66, wide, 0x0f7e, 0, RAX);
                    self.opcode(0, wide, 0x0fba, 0, 0, RAX, false); // BTC
                    self.byte(0xf8 | RAX);
                    self.byte(if wide { 63 } else { 31 });
                    self.sse(0x66, wide, 0x0f6e, 0, RAX);
                }
            }
            Op::FmaxScalar
            | Op::FminScalar
            | Op::FmaxnmScalar
            | Op::FminnmScalar
            | Op::FmaxpScalar
            | Op::FmaxnmpScalar => {
                if matches!(op, Op::FmaxpScalar | Op::FmaxnmpScalar) && !bit(word, 29) {
                    self.half_extreme_pair_scalar(word);
                    self.set_number(d, 0, 4);
                    return;
                }
                if matches!(
                    op,
                    Op::FmaxScalar | Op::FminScalar | Op::FmaxnmScalar | Op::FminnmScalar
                ) && bits(word, 22, 2) == 3
                {
                    self.half_extreme_scalar(op, n, m);
                    self.set_number(d, 0, 4);
                    return;
                }
                self.number_of(0, n, f);
                let max = if matches!(op, Op::FmaxpScalar | Op::FmaxnmpScalar) {
                    let size = if wide { 8 } else { 4 };
                    self.get(1, n, size, size);
                    !bit(word, 23)
                } else {
                    self.number_of(1, m, f);
                    matches!(op, Op::FmaxScalar | Op::FmaxnmScalar)
                };
                self.sse(vector, false, 0x0f2e, 0, 1);
                self.give_up(PARITY); // for NaN
                self.code.extend([0x75, 5]); // JNE for all but two that are the same or both zero
                self.sse(0, false, if max { 0x0f54 } else { 0x0f56 }, 0, 1);
                self.code.extend([0xeb, 4]);
                self.sse(scalar, false, if max { 0x0f5f } else { 0x0f5d }, 0, 1);
                // Flush denormal winners to signed zero when FPCR.FZ (DAZ|FTZ) is active.
                self.rm(
                    scalar,
                    false,
                    0x0f59,
                    0,
                    Self::table(WORD_NUMBERS + if wide { 16 } else { 14 }),
                    false,
                );
            }
            Op::FaddpScalar => {
                if !bit(word, 29) {
                    self.hold_vector(n, true);
                    self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
                    self.take_lane(RAX, n, 0, 1);
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                    self.cvt_ph2ps(0, 0);
                    self.take_lane(RAX, n, 2, 1);
                    self.sse(0x66, false, 0x0f6e, 1, RAX);
                    self.cvt_ph2ps(1, 1);
                    self.sse(0xf3, false, 0x0f58, 0, 1);
                    self.check_half_1s();
                    self.cvt_ps2ph(0, 0);
                    self.sse(0x66, false, 0x0f7e, 0, RAX);
                    self.rr(false, 0x0fb7, RAX, RAX);
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                    self.set_number(d, 0, 4);
                    return;
                }
                let size = if wide { 8 } else { 4 };
                self.number_of(0, n, f);
                self.get(1, n, size, size);
                self.sse(scalar, false, 0x0f58, 0, 1);
                self.check_number(f);
            }
            Op::Fcvtzs | Op::Fcvtns | Op::Fcvtps | Op::Fcvtms | Op::Fcvtas => {
                if bit(word, 20) {
                    self.fcvt_vector_half(op, word);
                    self.set_number(d, 0, if bit(word, 28) { 4 } else { 16 });
                    return;
                }
                if wide {
                    self.fcvt_vector_double(op, word);
                    self.set_number(d, 0, if bit(word, 28) { 8 } else { 16 });
                    return;
                }
                let size = match (bit(word, 28), bit(word, 30)) {
                    (true, _) => 4,
                    (_, true) => 16,
                    _ => 8,
                };
                self.get(0, n, 0, size);
                if op != Op::Fcvtzs {
                    self.flush_denormals(0, false);
                    if op == Op::Fcvtas {
                        self.check_finite_vector(0, Single);
                        self.round_away_vector(Single);
                    } else {
                        let mode = match op {
                            Op::Fcvtns => 8,
                            Op::Fcvtps => 10,
                            _ => 9,
                        };
                        self.sse(0, false, 0x0f28, 1, 0);
                        self.code.extend([0x66, 0x0f, 0x3a, 0x08, 0xc8, mode]); // ROUNDPS xmm1, xmm0, mode
                    }
                    if bit(word, 29) {
                        self.four(2, 0x4eff_ffff);
                        self.sse(0, false, 0x0f28, 3, 1);
                        self.code.extend([0x66, 0x0f, 0x38, 0x3f, 0xda]); // PMAXUD xmm3, xmm2
                        self.sse(0x66, false, 0x0f76, 2, 3); // PCMPEQD
                        self.sse(0, false, 0x0f50, RAX, 2);
                        self.ri(false, 7, RAX, 15);
                        self.give_up(NOT_EQUAL);
                    }
                    // Convert rounded operand first, check signed overflow before triggering PE from original.
                    self.sse(0xf3, false, 0x0f5b, 3, 1); // CVTTPS2DQ xmm3, xmm1
                    if !bit(word, 29) {
                        self.four(1, 0x8000_0000);
                        self.sse(0x66, false, 0x0f76, 1, 3);
                        self.sse(0, false, 0x0f50, RAX, 1);
                        self.rr(false, 0x85, RAX, RAX);
                        self.give_up(NOT_EQUAL);
                    }
                    self.sse(0xf3, false, 0x0f5b, 2, 0); // CVTTPS2DQ xmm2, xmm0 (sets PE if fractional)
                    self.sse(0, false, 0x0f28, 0, 3);
                } else if bit(word, 29) {
                    // From 0 to the last number below 2^31. The host's flags would be wrong for others.
                    self.four(1, 0x4eff_ffff);
                    self.sse(0, false, 0x0f28, 2, 0);
                    self.code.extend([0x66, 0x0f, 0x38, 0x3f, 0xd1]); // PMAXUD
                    self.sse(0x66, false, 0x0f76, 1, 2); // PCMPEQD
                    self.sse(0, false, 0x0f50, RAX, 1);
                    self.ri(false, 7, RAX, 15);
                    self.give_up(NOT_EQUAL);
                    self.sse(0xf3, false, 0x0f5b, 0, 0); // CVTTPS2DQ
                } else {
                    self.sse(0xf3, false, 0x0f5b, 0, 0);
                    // What the host gives for all that does not fit.
                    self.four(1, 0x8000_0000);
                    self.sse(0x66, false, 0x0f76, 1, 0);
                    self.sse(0, false, 0x0f50, RAX, 1);
                    self.rr(false, 0x85, RAX, RAX);
                    self.give_up(NOT_EQUAL);
                }
                self.only(size, 0);
            }
            Op::Frintn
            | Op::Frintp
            | Op::Frintm
            | Op::Frintz
            | Op::Frinta
            | Op::Frintx
            | Op::Frinti => {
                if bit(word, 20) {
                    self.half_frint_vector(op, word);
                    self.set_number(d, 0, 16);
                    return;
                }
                let size = if bit(word, 30) { 16 } else { 8 };
                self.get(0, n, 0, size);
                self.flush_denormals(0, wide);
                if op == Op::Frinta {
                    self.check_finite_vector(0, f);
                    self.round_away_vector(f);
                    self.sse(0, false, 0x0f28, 0, 1);
                } else {
                    let mode = match op {
                        Op::Frintn => 8,
                        Op::Frintp => 10,
                        Op::Frintm => 9,
                        Op::Frintz => 11,
                        Op::Frintx => 4,
                        _ => 12,
                    };
                    self.code.extend([
                        0x66,
                        0x0f,
                        0x3a,
                        if wide { 0x09 } else { 0x08 },
                        0xc0,
                        mode,
                    ]);
                    self.check_vector(f);
                }
                self.only(size, 0);
            }
            Op::Fcvtl => {
                let upper = if bit(word, 30) { 8 } else { 0 };
                if bit(word, 22) {
                    self.get(0, n, upper, 8);
                    self.sse(0, false, 0x0f5a, 0, 0); // CVTPS2PD
                    self.check_vector(Double);
                } else {
                    self.hold_vector(n, true);
                    self.give_up_on_fpcr(1 << 26); // AHP
                    self.get(0, n, upper, 8);
                    self.cvt_ph2ps(0, 0);
                    self.check_vector(Single);
                }
                self.set_number(d, 0, 16);
                return;
            }
            Op::Fcvtn => {
                if bit(word, 30) {
                    self.hold_vector(d, true);
                }
                if bit(word, 22) {
                    self.get(0, n, 0, 16);
                    self.sse(0x66, false, 0x0f5a, 0, 0); // CVTPD2PS
                    self.check_vector(Single);
                } else {
                    self.hold_vector(n, true);
                    self.give_up_on_fpcr(1 << 26); // AHP
                    self.get(0, n, 0, 16);
                    self.check_half_4s();
                    self.cvt_ps2ph(0, 0);
                }
                if bit(word, 30) {
                    self.get(1, d, 0, 8);
                    self.sse(0x66, false, 0x0f6c, 1, 0);
                    self.set_number(d, 1, 16);
                } else {
                    self.only(8, 0);
                    self.set_number(d, 0, 8);
                }
                return;
            }
            Op::FsqrtScalar => {
                if bits(word, 22, 2) == 3 {
                    self.hold_vector(n, true);
                    self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
                    self.take_lane(RAX, n, 0, 1);
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                    self.cvt_ph2ps(0, 0);
                    self.sse(0xf3, false, 0x0f51, 0, 0);
                    self.check_half_1s();
                    self.cvt_ps2ph(0, 0);
                    self.sse(0x66, false, 0x0f7e, 0, RAX);
                    self.rr(false, 0x0fb7, RAX, RAX);
                    self.sse(0x66, false, 0x0f6e, 0, RAX);
                    self.set_number(d, 0, 4);
                    return;
                }
                if fast_fp_direct {
                    let a = self.read(0, n, f.size(), true);
                    let to = self.hold_vector(d, false);
                    self.three(scalar, 0x51, to, a, a); // VSQRTSS/VSQRTSD (preserves upper zeros of `a`)
                    self.is_now(to, d, f.size());
                    return;
                }
                self.number_of(0, n, f);
                self.sse(scalar, false, 0x0f51, 0, 0);
                self.check_number(f);
            }
            Op::FmaddScalar => {
                if bits(word, 22, 2) == 3 {
                    self.half_madd_scalar(word);
                    self.set_number(d, 0, 4);
                    return;
                }
                let ra = bits(word, 10, 5);
                let opcode = match (bit(word, 21), bit(word, 15)) {
                    (false, false) => 0xb9,
                    (false, true) => 0xbd,
                    (true, false) => 0xbf,
                    (true, true) => 0xbb,
                };
                if fast_fp_direct {
                    let a = self.read(1, n, f.size(), false);
                    let b = self.read(2, m, f.size(), false);
                    if d == ra {
                        let to = self.hold_vector(d, true);
                        let known = self.held.vectors[to as usize].map_or(16, |h| h.size);
                        if known > f.size() {
                            self.get(to, ra, 0, f.size());
                        }
                        self.fused(wide, opcode, to, a, b);
                        self.is_now(to, d, f.size());
                        return;
                    }
                    if d != n && d != m {
                        let to = self.hold_vector(d, false);
                        self.get(to, ra, 0, f.size());
                        self.fused(wide, opcode, to, a, b);
                        self.is_now(to, d, f.size());
                        return;
                    }
                    self.number_of(0, ra, f);
                    self.fused(wide, opcode, 0, a, b);
                    self.set_number(d, 0, f.size());
                    return;
                }
                self.number_of(0, ra, f);
                let a = self.read(1, n, f.size(), false);
                let b = self.read(2, m, f.size(), false);
                self.fused(wide, opcode, 0, a, b);
                self.check_number(f);
            }
            Op::Fcvt => {
                let from_kind = bits(word, 22, 2);
                let to_kind = bits(word, 15, 2);
                if from_kind == 3 || to_kind == 3 {
                    self.convert_half(n, from_kind, to_kind);
                    self.set_number(d, 0, if to_kind == 1 { 8 } else { 4 });
                    return;
                }
                if fast_fp_direct {
                    let a = self.read(1, n, f.size(), false);
                    let to = self.hold_vector(d, false);
                    if to != a {
                        self.sse(0, false, 0x0f57, to, to);
                        self.sse(scalar, false, 0x0f5a, to, a);
                    } else {
                        self.sse(0, false, 0x0f57, 0, 0);
                        self.three(scalar, 0x5a, to, 0, a);
                    }
                    self.is_now(to, d, if f == Double { 4 } else { 8 });
                    return;
                }
                self.number_of(1, n, f);
                self.sse(0, false, 0x0f57, 0, 0);
                self.sse(scalar, false, 0x0f5a, 0, 1);
                self.check_number(if f == Double { Single } else { Double });
            }
            Op::CvtfInt => {
                let mut from = general.unwrap_or_else(|| self.x(31, RAX));
                let mut long = bit(word, 31);
                if bit(word, 16) && long {
                    // The upper half of these does not fit the host's instruction.
                    self.rr(true, 0x85, from, from);
                    self.give_up(NEGATIVE);
                } else if bit(word, 16) {
                    self.mov(false, RAX, from);
                    (from, long) = (RAX, true);
                }
                if fast_fp_direct {
                    let to = self.hold_vector(d, false);
                    self.sse(0, false, 0x0f57, to, to);
                    self.sse(scalar, long, 0x0f2a, to, from);
                    self.is_now(to, d, f.size());
                    return;
                }
                self.sse(0, false, 0x0f57, 0, 0);
                self.sse(scalar, long, 0x0f2a, 0, from);
            }
            Op::FcvtInt if bits(word, 16, 5) != 0b11000 => {
                self.integer_of(word, f);
                return;
            }
            Op::FcvtInt => {
                let long = bit(word, 31);
                self.number_of(0, n, f);
                self.sse(scalar, long, 0x0f2c, RAX, 0);
                // What the host gives for all that does not fit.
                self.number(RCX, if long { 1 << 63 } else { 1 << 31 });
                self.rr(long, 0x3b, RAX, RCX);
                self.give_up(EQUAL);
                let to = self.result(d);
                self.mov(true, to, RAX);
                return;
            }
            Op::FrintScalar => {
                if bits(word, 22, 2) == 3 {
                    self.half_frint_scalar(word);
                    self.set_number(d, 0, 4);
                    return;
                }
                self.number_of(0, n, f);
                // ROUNDSS/ROUNDSD ignore MXCSR.DAZ; multiply by 1.0 to flush denormals when FZ is set.
                self.rm(
                    scalar,
                    false,
                    0x0f59,
                    0,
                    Self::table(WORD_NUMBERS + if wide { 16 } else { 14 }),
                    false,
                );
                // Even, up, down, zero, and twice the mode of FPCR. Only FRINTX says that it was not exact.
                let mode = [8, 10, 9, 11, 0, 0, 4, 12][bits(word, 15, 3) as usize];
                if bits(word, 15, 3) == 4 {
                    // Away from zero for the half: twice what is behind the point says whether it is one more. All of this is
                    // exact, but for the sign of zero, which is that of the operand.
                    self.check_number_inner(f, true);
                    let sign = if wide { 1 << 63 } else { 0x8000_0000 };
                    self.zeros(1);
                    self.round(f, 1, 0, 11);
                    self.sse(0, false, 0x0f28, 2, 0);
                    self.sse(scalar, false, 0x0f5c, 2, 1);
                    self.sse(scalar, false, 0x0f58, 2, 2);
                    self.round(f, 2, 2, 11);
                    self.sse(scalar, false, 0x0f58, 1, 2);
                    self.number(RAX, sign);
                    self.xmm_from(2, RAX);
                    self.sse(0, false, 0x0f54, 0, 2);
                    self.sse(0, false, 0x0f55, 2, 1); // ANDNPS
                    self.sse(0, false, 0x0f56, 0, 2);
                } else {
                    self.round(f, 0, 0, mode);
                    self.check_number(f);
                }
            }
            Op::Cvtf if bit(word, 20) => {
                self.half_cvtf(word);
                self.set_number(d, 0, if bit(word, 28) { 4 } else { 16 });
                return;
            }
            Op::Cvtf if bit(word, 28) || f == Double => {
                let unsigned = bit(word, 29);
                if wide {
                    let lanes = if bit(word, 28) { 1 } else { 2 };
                    self.zeros(2);
                    for lane in 0..lanes {
                        self.take_lane(RAX, n, 8 * lane, 3);
                        self.convert_int_scaled(Double, true, unsigned, 0);
                        if lane == 0 {
                            self.sse(0, false, 0x0f28, 2, 0);
                        } else {
                            self.sse(0x66, false, 0x0f6c, 2, 0);
                        }
                    }
                    self.sse(0, false, 0x0f28, 0, 2);
                } else {
                    self.sse(0, false, 0x0f57, 0, 0);
                    self.take_lane(RAX, n, 0, 2);
                    if !unsigned {
                        self.rr(true, 0x63, RAX, RAX); // MOVSXD
                    }
                    self.sse(scalar, true, 0x0f2a, 0, RAX);
                }
            }
            Op::Cvtf => {
                let one = bit(word, 28);
                let size = if one { 4 } else { 8 << bits(word, 30, 1) };
                self.get(0, n, 0, size);
                if bit(word, 29) {
                    // Unsigned 32-bit vector -> f32: split into lo 16 bits and hi 16 bits (exact), then ADDPS.
                    self.sse(0, false, 0x0f28, 1, 0);
                    self.code.extend([0x66, 0x0f, 0x72, 0xd1, 16]); // PSRLD xmm1, 16
                    self.four(2, 0xffff);
                    self.sse(0x66, false, 0x0fdb, 0, 2); // PAND xmm0, 0xffff
                    self.sse(0, false, 0x0f5b, 0, 0); // CVTDQ2PS xmm0, xmm0
                    self.sse(0, false, 0x0f5b, 1, 1); // CVTDQ2PS xmm1, xmm1
                    self.four(2, 0x4780_0000); // 65536.0_f32
                    self.sse(0, false, 0x0f59, 1, 2); // MULPS xmm1, 65536.0
                    self.sse(0, false, 0x0f58, 0, 1); // ADDPS xmm0, xmm1
                    self.only(size, 0);
                } else {
                    self.sse(0, false, 0x0f5b, 0, 0); // CVTDQ2PS
                }
            }
            Op::Fcmeq | Op::Fcmge | Op::Fcmgt | Op::Facge | Op::Facgt => {
                if !bit(word, 21) {
                    self.half_compare_lanes(op, word);
                    return;
                }
                self.compare_lanes(op, word, f);
            }
            Op::FcmgtZero | Op::FcmgeZero | Op::FcmeqZero | Op::FcmleZero | Op::FcmltZero => {
                if bit(word, 20) {
                    self.half_compare_lanes(op, word);
                    return;
                }
                self.compare_lanes(op, word, f);
            }
            Op::FmaxAcross | Op::FmaxnmAcross => {
                if !bit(word, 29) {
                    self.half_extreme_across(word);
                    self.set_number(d, 0, 4);
                    return;
                }
                self.get(0, n, 0, 16);
                for _ in 0..2 {
                    self.sse(0, false, 0x0f28, 1, 0);
                    self.pairs(false);
                    self.extreme_numbers(!bit(word, 23), vector);
                }
                self.only(4, 0);
            }
            Op::CvtfFixed => {
                self.cvtf_fixed(word, general);
                let out_size = if bits(word, 22, 2) == 1 { 8 } else { 4 };
                self.set_number(d, 0, out_size);
                return;
            }
            Op::CvtfFixedVector => {
                self.cvtf_fixed_vector(word);
                return;
            }
            Op::FcvtFixed => {
                self.fcvt_fixed(word, f);
                return;
            }
            Op::FcvtFixedVector => {
                self.fcvt_fixed_vector(word);
                return;
            }
            Op::Frsqrte | Op::Frecpe => self.estimate(op, word, f),
            Op::Frsqrts | Op::Frecps => self.step_op(op, word, f),
            Op::Fsqrt if bit(word, 20) => {
                self.half_sqrt_vector(word);
                self.set_number(d, 0, 16);
                return;
            }
            Op::Fadd | Op::Fsub | Op::Fmul | Op::Fdiv | Op::Fabd | Op::Fmulx if !bit(word, 21) => {
                self.half_binary_vector(op, word);
                self.set_number(d, 0, if bit(word, 28) { 4 } else { 16 });
                return;
            }
            Op::FaddPair | Op::FmaxPair | Op::FminPair | Op::FmaxnmPair | Op::FminnmPair
                if !bit(word, 21) =>
            {
                self.half_pair_vector(op, word);
                self.set_number(d, 0, 16);
                return;
            }
            Op::Fmla | Op::Fmls if !bit(word, 21) => {
                self.half_fma_vector(op, word);
                self.set_number(d, 0, 16);
                return;
            }
            Op::FmlaFmlsElement if !bit(word, 23) => {
                self.half_fma_element(word);
                return;
            }
            Op::Fmax | Op::Fmin | Op::Fmaxnm | Op::Fminnm if !bit(word, 21) => {
                self.half_extreme_vector(op, word);
                self.set_number(d, 0, 16);
                return;
            }
            Op::FmulElement | Op::FmulxElement if !bit(word, 23) => {
                self.half_mul_element(op, word);
                return;
            }
            _ => {
                if self.vectors(op, word, f, vector) {
                    return;
                }
            }
        }
        // A number alone has zeros above it. FCVT can make a longer one.
        let size = if op == Op::Fcvt { 8 } else { f.size() };
        self.set_number(d, 0, if bit(word, 28) { size } else { 16 });
    }

    /// Ones in each lane where the comparison holds.
    fn compare_lanes(&mut self, op: Op, word: u32, f: Format) {
        let size = match (bit(word, 28), f, bit(word, 30)) {
            (true, Single, _) => 4,
            (false, _, true) => 16,
            _ => 8,
        };
        self.get(0, bits(word, 5, 5), 0, size);
        let zero = !matches!(op, Op::Fcmeq | Op::Fcmge | Op::Fcmgt | Op::Facge | Op::Facgt);
        if zero {
            self.sse(0, false, 0x0f57, 1, 1);
        } else {
            self.get(1, bits(word, 16, 5), 0, size);
        }
        if matches!(op, Op::Facge | Op::Facgt) {
            self.number(RAX, if f == Double { u64::MAX >> 1 } else { 0x7fff_ffff_7fff_ffff });
            self.xmm_from(2, RAX);
            self.sse(0x66, false, 0x0f6c, 2, 2);
            self.sse(0, false, 0x0f54, 0, 2);
            self.sse(0, false, 0x0f54, 1, 2);
        }
        // CMPPS has equal, less, and less or equal.
        let (kind, swapped) = match op {
            Op::Fcmeq | Op::FcmeqZero => (0, false),
            Op::Fcmgt | Op::Facgt | Op::FcmgtZero => (1, true),
            Op::Fcmge | Op::Facge | Op::FcmgeZero => (2, true),
            Op::FcmltZero => (1, false),
            _ => (2, false),
        };
        let (to, from) = if swapped { (1, 0) } else { (0, 1) };
        self.sse(f.vector(), false, 0x0fc2, to, from);
        self.byte(kind);
        if swapped {
            self.sse(0, false, 0x0f28, 0, 1);
        }
        self.only(size, 0);
    }

    /// ROUNDSS and ROUNDSD. `mode` is 0 for even, 1 down, 2 up, 3 zero and 4 as MXCSR says, and 8 more without the flag for an inexact result.
    fn round(&mut self, f: Format, to: Reg, from: Reg, mode: u8) {
        self.code.extend([0x66, 0x0f, 0x3a, if f == Double { 0x0b } else { 0x0a }]);
        self.code.extend([0xc0 | to << 3 | from, mode]);
    }

    /// FCVTNS and its relatives. What does not fit is for the interpreter, before a flag is set that only the host sets.
    fn integer_of(&mut self, word: u32, f: Format) {
        let (d, n) = (bits(word, 0, 5), bits(word, 5, 5));
        let (long, unsigned) = (bit(word, 31), bit(word, 16));
        let (scalar, wide) = (f.scalar(), f == Double);
        self.number_of(0, n, f);
        // ROUNDSS/ROUNDSD ignore MXCSR.DAZ; multiply by 1.0 to flush denormals when FZ is set.
        self.rm(
            scalar,
            false,
            0x0f59,
            0,
            Self::table(WORD_NUMBERS + if wide { 16 } else { 14 }),
            false,
        );
        if bit(word, 18) {
            // Away from zero (FCVTAS / FCVTAU).
            self.check_number_inner(f, true);
            self.zeros(1);
            self.round(f, 1, 0, 11);
            self.sse(0, false, 0x0f28, 2, 0);
            self.sse(scalar, false, 0x0f5c, 2, 1);
            self.sse(scalar, false, 0x0f58, 2, 2);
            self.round(f, 2, 2, 11);
            self.sse(scalar, false, 0x0f58, 1, 2);
            let sign = if wide { 1 << 63 } else { 0x8000_0000 };
            self.number(RAX, sign);
            self.xmm_from(2, RAX);
            self.sse(0, false, 0x0f28, 3, 2);
            self.sse(0, false, 0x0f54, 3, 0);
            self.sse(0, false, 0x0f55, 2, 1);
            self.sse(0, false, 0x0f56, 2, 3);
            self.sse(0, false, 0x0f28, 1, 2);
        } else {
            self.round(f, 1, 0, [8, 10, 9, 11][bits(word, 19, 2) as usize]);
        }
        if unsigned && long {
            self.sse(0x66, wide, 0x0f7e, 1, RAX);
            // The number 2^63, below which are all that are neither negative nor too large.
            self.number(RCX, if wide { 0x43e0 << 48 } else { 0x5f00 << 16 });
            self.rr(wide, 0x3b, RAX, RCX);
            self.give_up(NOT_BELOW);
        }
        self.sse(scalar, long || unsigned, 0x0f2c, RAX, 1);
        if !unsigned {
            self.number(RCX, if long { 1 << 63 } else { 1 << 31 });
            self.rr(long, 0x3b, RAX, RCX);
            self.give_up(EQUAL);
        } else if !long {
            self.mov(true, RCX, RAX);
            self.shift(true, 5, RCX, 32);
            self.give_up(NOT_EQUAL);
        }
        // For the flag of an inexact result.
        self.sse(scalar, true, 0x0f2c, RDX, 0);
        let to = self.result(d);
        self.mov(true, to, RAX);
    }

    /// FADD, FSUB, FMUL, FMULX, FMLA and FMLS, also with one element for all lanes.
    /// Returns `true` when the result was written directly to `Vd` without using `XMM0`.
    fn vectors(&mut self, op: Op, word: u32, f: Format, vector: u8) -> bool {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let wide = f == Double;
        let element = matches!(op, Op::FmulElement | Op::FmlaFmlsElement | Op::FmulxElement);
        let one = (element || matches!(op, Op::Fabd | Op::Fmulx)) && bit(word, 28);
        // Zeros in the lanes above, where every operation here gives zero again.
        let size = match (one, bit(word, 30)) {
            (true, _) if wide => 8,
            (true, _) => 4,
            (_, true) => 16,
            _ => 8,
        };
        let pairs = matches!(
            op,
            Op::FaddPair | Op::FmaxPair | Op::FmaxnmPair | Op::FminPair | Op::FminnmPair
        );
        let fused = matches!(op, Op::Fmla | Op::Fmls | Op::FmlaFmlsElement);
        let fast_direct_vec = self.around.fast_fp && size == 16 && !pairs;
        // These need both in registers that they can change.
        let copies = pairs
            || matches!(
                op,
                Op::Fmax | Op::Fmaxnm | Op::Fmin | Op::Fminnm | Op::Fmulx | Op::FmulxElement
            )
            || (!fast_direct_vec && matches!(op, Op::Fdiv | Op::Fsqrt));
        let (mut a, mut b) = (0, 1);
        if copies {
            self.get(0, n, 0, size);
        } else {
            a = self.read(if fused { 2 } else { 0 }, n, size, true);
        }
        if element {
            let index =
                if wide { bits(word, 11, 1) } else { bits(word, 11, 1) << 1 | bits(word, 21, 1) };
            let bytes = if wide { 8 } else { 4 };
            if size == 16 {
                let from = self.hold_vector(m, true);
                self.sse(0x66, false, 0x0f70, 1, from); // PSHUFD
                self.byte(if wide { 0x44 + 0xaa * index as u8 } else { 0x55 * index as u8 });
            } else {
                self.get(1, m, index * bytes, bytes);
                if !one {
                    self.sse(0x66, false, 0x0f70, 1, 1);
                    self.byte(0xa0);
                }
            }
        } else if copies {
            self.get(1, m, 0, size);
        } else if op != Op::Fsqrt {
            b = self.read(1, m, size, true);
        }
        let op = match op {
            Op::FaddPair => Op::Fadd,
            Op::FmaxPair => Op::Fmax,
            Op::FmaxnmPair => Op::Fmaxnm,
            Op::FminPair => Op::Fmin,
            Op::FminnmPair => Op::Fminnm,
            _ => op,
        };
        if pairs {
            if size == 8 {
                // All four next to each other, and the results twice.
                self.sse(0x66, false, 0x0f6c, 0, 1);
                self.sse(0, false, 0x0f28, 1, 0);
            }
            self.pairs(wide);
        }
        let subtract = op == Op::Fmls || op == Op::FmlaFmlsElement && bit(word, 14);
        if self.around.fast_fp && (size == 16 || size == 8) && !pairs {
            match op {
                Op::Fmla | Op::Fmls | Op::FmlaFmlsElement => {
                    let to = self.hold_vector(d, true);
                    self.fused(wide, if subtract { 0xbc } else { 0xb8 }, to, a, b);
                    if size == 8 {
                        self.only(8, to);
                    }
                    self.is_now(to, d, size);
                    return true;
                }
                Op::Fadd | Op::Fsub | Op::Fmul | Op::FmulElement => {
                    let opcode = match op {
                        Op::Fadd => 0x58,
                        Op::Fsub => 0x5c,
                        _ => 0x59,
                    };
                    let to = self.hold_vector(d, false);
                    self.three(vector, opcode, to, a, b);
                    if size == 8 {
                        self.only(8, to);
                    }
                    self.is_now(to, d, size);
                    return true;
                }
                Op::Fdiv if size == 16 => {
                    let to = self.hold_vector(d, false);
                    self.three(vector, 0x5e, to, a, b);
                    self.is_now(to, d, 16);
                    return true;
                }
                Op::Fsqrt if size == 16 => {
                    let to = self.hold_vector(d, false);
                    self.sse(vector, false, 0x0f51, to, a);
                    self.is_now(to, d, 16);
                    return true;
                }
                _ => {}
            }
        }
        match op {
            Op::Fmla | Op::Fmls | Op::FmlaFmlsElement => {
                self.get(0, d, 0, size);
                self.fused(wide, if subtract { 0xbc } else { 0xb8 }, 0, a, b);
            }
            Op::Fdiv | Op::Fsqrt => {
                if size == 8 {
                    // No division of zeros above.
                    self.sse(0x66, false, 0x0f6c, 0, 0);
                    self.sse(0x66, false, 0x0f6c, 1, 1);
                }
                let from = u8::from(op == Op::Fdiv);
                self.sse(vector, false, if op == Op::Fdiv { 0x0f5e } else { 0x0f51 }, 0, from);
                self.only(size, 0);
            }
            Op::Fmax | Op::Fmaxnm | Op::Fmin | Op::Fminnm => {
                self.extreme_numbers(matches!(op, Op::Fmax | Op::Fmaxnm), vector);
                if pairs {
                    self.only(size, 0);
                }
                return false;
            }
            Op::Fadd => self.three(vector, 0x58, 0, a, b),
            Op::Fsub | Op::Fabd => self.three(vector, 0x5c, 0, a, b),
            Op::Fmulx | Op::FmulxElement => {
                // Reject Inf/NaN before multiplying so 0 * Inf never pollutes MXCSR.IE.
                self.check_finite_vector(0, f);
                self.check_finite_vector(1, f);
                self.three(vector, 0x59, 0, 0, 1);
            }
            _ => self.three(vector, 0x59, 0, a, b),
        }
        self.check_vector(f);
        if op == Op::Fabd {
            self.with_table(1, 0xdb, 0, 0, WORD_NUMBERS + if wide { 6 } else { 0 }); // VPAND
        }
        // Zero less zero is negative when numbers are rounded down.
        self.only(size, 0);
        false
    }

    /// XMM0 gets the first ones of all pairs in XMM0 and then XMM1, and XMM1 the second ones. Changes XMM2.
    fn pairs(&mut self, wide: bool) {
        self.sse(0, false, 0x0f28, 2, 0);
        for (to, order) in [(0, if wide { 0 } else { 0x88 }), (2, if wide { 3 } else { 0xdd })] {
            self.sse(if wide { 0x66 } else { 0 }, false, 0x0fc6, to, 1); // SHUFPS or SHUFPD
            self.byte(order);
        }
        self.sse(0, false, 0x0f28, 1, 2);
    }

    /// The larger ones of XMM0 and XMM1, or the smaller ones, with NaN lanes handled in cold code.
    /// Changes RAX and XMM2.
    fn extreme_numbers(&mut self, max: bool, vector: u8) {
        self.sse(0, false, 0x0f28, 2, 0);
        self.sse(vector, false, 0x0fc2, 2, 1); // CMPUNORDPS / CMPUNORDPD
        self.byte(3);
        self.sse(0, false, 0x0f50, RAX, 2);
        self.rr(false, 0x85, RAX, RAX);
        self.give_up(NOT_EQUAL);
        // The host takes the second of two zeros, so it is asked for both.
        let opcode = if max { 0x0f5f } else { 0x0f5d };
        self.sse(0, false, 0x0f28, 2, 1);
        self.sse(vector, false, opcode, 2, 0);
        self.sse(vector, false, opcode, 0, 1);
        self.sse(0, false, if max { 0x0f54 } else { 0x0f56 }, 0, 2);
        // Flush denormal winners to signed zero when FPCR.FZ (DAZ|FTZ) is active.
        self.flush_denormals(0, vector == 0x66);
        self.checked_result = self.here();
    }

    /// Multiplies `reg` by 1.0 in place (`VMULPS` or `VMULPD`) to flush denormals under DAZ/FTZ.
    fn flush_denormals(&mut self, reg: Reg, double: bool) {
        let (pp, word) = if double { (1, WORD_NUMBERS + 16) } else { (0, WORD_NUMBERS + 14) };
        let offset = Self::table(word).offset;
        if let Ok(disp8) = i8::try_from(offset) {
            self.code.extend([
                0xc4,
                0xc1,
                (!reg & 15) << 3 | pp,
                0x59,
                0x47 | (reg & 7) << 3,
                disp8 as u8,
            ]);
        } else {
            self.code.extend([0xc4, 0xc1, (!reg & 15) << 3 | pp, 0x59, 0x87 | (reg & 7) << 3]);
            self.code.extend(offset.to_le_bytes());
        }
    }

    /// `FRSQRTE` and `FRECPE` for single and double precision, scalar and vector.
    fn estimate(&mut self, op: Op, word: u32, f: Format) {
        let (n, wide, one, q) = (bits(word, 5, 5), f == Double, bit(word, 28), bit(word, 30));
        let size = match (one, wide, q) {
            (true, true, _) => 8,
            (true, false, _) => 4,
            (false, _, true) => 16,
            (false, _, false) => 8,
        };
        let rsqrt = op == Op::Frsqrte;
        let lut = if rsqrt { self.around.rsqrte_lut } else { self.around.recpe_lut };
        if !wide && one {
            // Scalar single precision (1S).
            self.number_of(0, n, Single);
            self.rm(0xf3, false, 0x0f59, 0, Self::table(WORD_NUMBERS + 14), false);
            self.sse(0x66, false, 0x0f7e, 0, RAX);
            if rsqrt {
                self.lea(false, RCX, Address { base: RAX, index: None, offset: -0x0080_0000 });
                self.ri(false, 7, RCX, 0x7f00_0000);
                self.code.extend([0x0f, 0x83, 0, 0, 0, 0]); // JAE special
                let to_special = self.here();
                self.mov(false, RCX, RAX);
                self.shift(false, 5, RCX, 16);
                self.ri(false, 4, RCX, 0xff);
                self.shift(false, 5, RAX, 23);
                self.rr(false, 0xf7, 3, RAX); // NEG EAX
                self.ri(false, 0, RAX, 380);
                self.shift(false, 5, RAX, 1);
                self.shift(false, 4, RAX, 23);
                self.code.extend([0x48, 0x8d, 0x15]); // LEA RDX, [RIP + lut]
                self.distance(lut);
                self.rm(
                    0,
                    false,
                    0x0b,
                    RAX,
                    Address { base: RDX, index: Some((RCX, 2)), offset: 0 },
                    false,
                );
                self.code.extend([0xe9, 0, 0, 0, 0]); // JMP done
                let to_done = self.here();
                self.arrive(to_special);
                // Handle +/-0.0 inline: result is +/-Inf with DZC set.
                self.mov(false, RCX, RAX);
                self.ri(false, 4, RCX, 0x7fff_ffff);
                self.give_up(NOT_EQUAL);
                self.ri(false, 1, RAX, 0x7f80_0000);
                self.rm(0, false, 0x83, 1, Self::fpsr(), false);
                self.byte(2);
                self.arrive(to_done);
            } else {
                self.mov(false, RCX, RAX);
                self.ri(false, 4, RCX, 0x7fff_ffff);
                self.ri(false, 5, RCX, 0x0080_0000);
                self.ri(false, 7, RCX, 0x7e00_0000);
                self.give_up(ABOVE_OR_EQUAL);
                self.mov(false, RCX, RAX);
                self.shift(false, 5, RCX, 15);
                self.ri(false, 4, RCX, 0xff);
                self.code.extend([0x48, 0x8d, 0x15]); // LEA RDX, [RIP + lut]
                self.distance(lut);
                self.rm(
                    0,
                    false,
                    0x8b,
                    RDX,
                    Address { base: RDX, index: Some((RCX, 2)), offset: 0 },
                    false,
                );
                self.mov(false, RCX, RAX);
                self.ri(false, 4, RAX, 0x8000_0000_u32 as i32);
                self.rr(false, 0x0b, RAX, RDX);
                self.shift(false, 5, RCX, 23);
                self.ri(false, 4, RCX, 0xff);
                self.rr(false, 0xf7, 3, RCX); // NEG ECX
                self.ri(false, 0, RCX, 253);
                self.shift(false, 4, RCX, 23);
                self.rr(false, 0x0b, RAX, RCX);
            }
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            return;
        }
        if !wide {
            // Vector single precision (2S / 4S).
            self.get(0, n, 0, size);
            if size == 8 {
                self.sse(0x66, false, 0x0f6c, 0, 0); // PUNPCKLQDQ
            }
            self.flush_denormals(0, false);
            if rsqrt {
                // Check whether all 4 lanes are positive normal (0x0080_0000 <= lane <= 0x7f7f_ffff).
                self.with_table(1, 0xfa, 1, 0, WORD_NUMBERS + 4); // VPSUBD xmm1, xmm0, [0x0080_0000]
                self.four(2, 0x7eff_ffff);
                self.sse(0, false, 0x0f28, 3, 2);
                self.code.extend([0x66, 0x0f, 0x38, 0x3f, 0xd9]); // PMAXUD xmm3, xmm1
                self.sse(0x66, false, 0x0f76, 3, 2); // PCMPEQD xmm3, xmm2
                self.sse(0, false, 0x0f50, RAX, 3);
                self.ri(false, 7, RAX, 15);
                self.code.extend([0x0f, 0x85, 0, 0, 0, 0]); // JNE special
                let to_special = self.here();
                self.rsqrte_4s_body(lut);
                self.code.extend([0xe9, 0, 0, 0, 0]); // JMP done
                let to_done = self.here();
                self.arrive(to_special);
                // Allow +/-0.0 lanes (e.g. (x, y, z, 0.0) vectors): blend +/-Inf and set DZC.
                self.with_table(1, 0xdb, 1, 0, WORD_NUMBERS); // VPAND xmm1, xmm0, [0x7fff_ffff]
                self.zeros(2);
                self.sse(0x66, false, 0x0f76, 1, 2); // PCMPEQD xmm1, xmm2 (zero_mask)
                self.sse(0x66, false, 0x0feb, 3, 1); // POR xmm3, xmm1 (normal | zero)
                self.sse(0, false, 0x0f50, RAX, 3);
                self.ri(false, 7, RAX, 15);
                self.give_up(NOT_EQUAL);
                self.rm(0, false, 0x83, 1, Self::fpsr(), false);
                self.byte(2);
                self.rsqrte_4s_body(lut);
                // Re-read Vn (already held in a vector register) to recover zero mask & sign bits.
                self.get(1, n, 0, size);
                if size == 8 {
                    self.sse(0x66, false, 0x0f6c, 1, 1);
                }
                self.flush_denormals(1, false);
                self.with_table(1, 0xdb, 2, 1, WORD_NUMBERS); // |orig|
                self.zeros(3);
                self.sse(0x66, false, 0x0f76, 2, 3); // xmm2 = zero_mask
                self.four(3, 0x8000_0000);
                self.sse(0x66, false, 0x0fdb, 1, 3); // xmm1 = sign of orig
                self.with_table(1, 0xeb, 3, 1, WORD_NUMBERS + 2); // VPOR xmm3, xmm1, [+Inf]
                self.sse(0x66, false, 0x0fdb, 3, 2); // xmm3 = zero_mask ? +/-Inf : 0
                self.sse(0x66, false, 0x0fdf, 2, 0); // PANDN xmm2, xmm0 = ~zero_mask & lut_res
                self.sse(0x66, false, 0x0feb, 2, 3); // POR xmm2, xmm3
                self.sse(0, false, 0x0f28, 0, 2);
                self.arrive(to_done);
            } else {
                // FRECPE 2S / 4S: all lanes must have 1 <= exp <= 252.
                self.with_table(1, 0xdb, 1, 0, WORD_NUMBERS); // |x|
                self.with_table(1, 0xfa, 2, 1, WORD_NUMBERS + 4); // |x| - 0x0080_0000
                self.four(3, 0x7dff_ffff);
                self.sse(0, false, 0x0f28, 1, 3);
                self.code.extend([0x66, 0x0f, 0x38, 0x3f, 0xca]); // PMAXUD xmm1, xmm2
                self.sse(0x66, false, 0x0f76, 1, 3); // PCMPEQD xmm1, xmm3
                self.sse(0, false, 0x0f50, RAX, 1);
                self.ri(false, 7, RAX, 15);
                self.give_up(NOT_EQUAL);
                self.sse(0, false, 0x0f28, 1, 0);
                self.code.extend([0x66, 0x0f, 0x72, 0xd1, 15]); // PSRLD xmm1, 15
                self.four(3, 0xff);
                self.sse(0x66, false, 0x0fdb, 1, 3); // PAND xmm1, 0xff
                self.code.extend([0x48, 0x8d, 0x15]); // LEA RDX, [RIP + lut]
                self.distance(lut);
                self.sse(0x66, false, 0x0f76, 3, 3); // PCMPEQD xmm3, xmm3
                self.code.extend([0xc4, 0xe2, 0x61, 0x90, 0x14, 0x8a]); // VPGATHERDD xmm2, [rdx+xmm1*4], xmm3
                self.sse(0, false, 0x0f28, 1, 0);
                self.code.extend([0x66, 0x0f, 0x72, 0xd1, 23]); // PSRLD xmm1, 23
                self.four(3, 0xff);
                self.sse(0x66, false, 0x0fdb, 1, 3);
                self.four(3, 253);
                self.sse(0x66, false, 0x0ffa, 3, 1); // PSUBD xmm3, xmm1
                self.code.extend([0x66, 0x0f, 0x72, 0xf3, 23]); // PSLLD xmm3, 23
                self.sse(0x66, false, 0x0feb, 2, 3);
                self.four(3, 0x8000_0000);
                self.sse(0x66, false, 0x0fdb, 0, 3);
                self.sse(0x66, false, 0x0feb, 0, 2);
            }
            self.only(size, 0);
            return;
        }
        // Double precision (1D / 2D).
        let lanes = if one { 1 } else { 2 };
        self.get(0, n, 0, size);
        self.flush_denormals(0, true);
        self.zeros(1);
        for lane in 0..lanes {
            if lane == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RAX); // MOVQ RAX, xmm0
            } else {
                self.sse_3a(true, 0x16, 0, RAX, 1); // PEXTRQ RAX, xmm0, 1
            }
            if rsqrt {
                self.mov(true, RCX, RAX);
                self.shift(true, 5, RCX, 52);
                self.ri(false, 5, RCX, 1); // exp - 1
                self.ri(false, 7, RCX, 2046);
                self.give_up(ABOVE_OR_EQUAL);
                self.mov(true, RCX, RAX);
                self.shift(true, 5, RCX, 45);
                self.ri(false, 4, RCX, 0xff);
                self.shift(true, 5, RAX, 52);
                self.rr(false, 0xf7, 3, RAX); // NEG EAX
                self.ri(false, 0, RAX, 3068);
                self.shift(false, 5, RAX, 1);
                self.shift(true, 4, RAX, 52);
                self.code.extend([0x48, 0x8d, 0x15]); // LEA RDX, [RIP + lut]
                self.distance(lut);
                self.rm(
                    0,
                    false,
                    0x8b,
                    RDX,
                    Address { base: RDX, index: Some((RCX, 2)), offset: 0 },
                    false,
                );
                self.shift(true, 4, RDX, 29);
                self.rr(true, 0x0b, RAX, RDX);
            } else {
                self.mov(true, RCX, RAX);
                self.shift(true, 5, RCX, 52);
                self.ri(false, 4, RCX, 0x7ff);
                self.ri(false, 5, RCX, 1); // exp - 1
                self.ri(false, 7, RCX, 2044); // 1 <= exp <= 2044
                self.give_up(ABOVE_OR_EQUAL);
                self.mov(true, RCX, RAX);
                self.shift(true, 5, RCX, 44);
                self.ri(false, 4, RCX, 0xff);
                self.code.extend([0x48, 0x8d, 0x15]); // LEA RDX, [RIP + lut]
                self.distance(lut);
                self.rm(
                    0,
                    false,
                    0x8b,
                    RDX,
                    Address { base: RDX, index: Some((RCX, 2)), offset: 0 },
                    false,
                );
                self.shift(true, 4, RDX, 29);
                self.mov(true, RCX, RAX);
                self.shift(true, 5, RAX, 63);
                self.shift(true, 4, RAX, 63); // sign bit only
                self.rr(true, 0x0b, RAX, RDX);
                self.shift(true, 5, RCX, 52);
                self.ri(false, 4, RCX, 0x7ff);
                self.rr(false, 0xf7, 3, RCX);
                self.ri(false, 0, RCX, 2045);
                self.shift(true, 4, RCX, 52);
                self.rr(true, 0x0b, RAX, RCX);
            }
            if lane == 0 {
                self.sse(0x66, true, 0x0f6e, 1, RAX); // MOVQ xmm1, RAX
            } else {
                self.sse_3a(true, 0x22, 1, RAX, 1); // PINSRQ xmm1, RAX, 1
            }
        }
        self.sse(0, false, 0x0f28, 0, 1);
    }

    /// Computes 4-lane single-precision `FRSQRTE` on `XMM0` into `XMM0`. Clobbers `XMM1..3`, `RAX`, `RDX`.
    fn rsqrte_4s_body(&mut self, lut: i64) {
        self.sse(0, false, 0x0f28, 1, 0);
        self.code.extend([0x66, 0x0f, 0x72, 0xd1, 16]); // PSRLD xmm1, 16
        self.four(3, 0xff);
        self.sse(0x66, false, 0x0fdb, 1, 3); // PAND xmm1, 0xff
        self.code.extend([0x66, 0x0f, 0x72, 0xd0, 23]); // PSRLD xmm0, 23
        self.four(2, 380);
        self.sse(0x66, false, 0x0ffa, 2, 0); // PSUBD xmm2, xmm0
        self.code.extend([0x66, 0x0f, 0x72, 0xd2, 1]); // PSRLD xmm2, 1
        self.code.extend([0x66, 0x0f, 0x72, 0xf2, 23]); // PSLLD xmm2, 23
        self.code.extend([0x48, 0x8d, 0x15]); // LEA RDX, [RIP + lut]
        self.distance(lut);
        self.sse(0x66, false, 0x0f76, 3, 3); // PCMPEQD xmm3, xmm3
        self.code.extend([0xc4, 0xe2, 0x61, 0x90, 0x04, 0x8a]); // VPGATHERDD xmm0, [rdx+xmm1*4], xmm3
        self.sse(0x66, false, 0x0feb, 0, 2); // POR xmm0, xmm2
    }

    /// `FRSQRTS` (`(3 - a * b) / 2`) and `FRECPS` (`2 - a * b`) for single and double precision, scalar and vector.
    fn step_op(&mut self, op: Op, word: u32, f: Format) {
        let (n, m, wide, one, q) =
            (bits(word, 5, 5), bits(word, 16, 5), f == Double, bit(word, 28), bit(word, 30));
        let size = match (one, wide, q) {
            (true, true, _) => 8,
            (true, false, _) => 4,
            (false, _, true) => 16,
            (false, _, false) => 8,
        };
        let root = op == Op::Frsqrts;
        let first = WORD_NUMBERS + if wide { 6 } else { 0 };
        let (map, greater, equal) = if wide { (2, 0x37, 0x29) } else { (1, 0x66, 0x76) };
        self.get(0, n, 0, size);
        self.get(1, m, 0, size);
        // Flush denormal inputs under DAZ/FTZ so 0 * Inf checks see flushed zeros.
        self.flush_denormals(0, wide);
        self.flush_denormals(1, wide);
        self.with_table(1, 0xdb, 2, 0, first); // |a|
        if root {
            // For FRSQRTS = 1.5 - (a * 0.5) * b, bail if 0 < |a| < 2 * FLT_MIN / DBL_MIN so a * 0.5 is exact.
            if wide {
                self.number(RAX, 2 << 52);
                self.xmm_from(3, RAX);
                self.sse(0x66, false, 0x0f6c, 3, 3);
                self.code.extend([0x66, 0x0f, 0x38, 0x37, 0xda]); // PCMPGTQ xmm3, xmm2
            } else {
                self.four(3, 0x0100_0000);
                self.sse(0x66, false, 0x0f66, 3, 2); // PCMPGTD xmm3, xmm2
            }
            self.sse(0x66, false, 0x0fdb, 3, 2); // PAND xmm3, xmm2
            self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xdb]); // PTEST xmm3, xmm3
            self.give_up(NOT_EQUAL);
        }
        // Check if any lane of a or b is +/-Inf (only then can 0 * Inf occur).
        self.with_table(1, 0xdb, 3, 1, first); // |b|
        self.with_table(map, equal, 2, 2, first + 2); // a_inf
        self.with_table(map, equal, 3, 3, first + 2); // b_inf
        self.sse(0x66, false, 0x0feb, 2, 3); // a_inf | b_inf
        self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xd2]); // PTEST xmm2, xmm2
        self.code.extend([0x0f, 0x84, 0, 0, 0, 0]); // JZ normal_fma
        let to_fma = self.here();
        // Zero out (0, Inf) and (Inf, 0) lane pairs so VFNMADD yields +1.5 / +2.0 without setting INVALID.
        let _ = greater;
        for zero_second in [true, false] {
            let (z_reg, i_reg) = if zero_second { (0, 1) } else { (1, 0) };
            self.with_table(1, 0xdb, 2, z_reg, first);
            self.zeros(3);
            if wide {
                self.code.extend([0x66, 0x0f, 0x38, 0x29, 0xd3]); // PCMPEQQ xmm2, xmm3
            } else {
                self.sse(0x66, false, 0x0f76, 2, 3); // PCMPEQD xmm2, xmm3
            }
            self.with_table(1, 0xdb, 3, i_reg, first);
            self.with_table(map, equal, 3, 3, first + 2);
            self.sse(0x66, false, 0x0fdb, 2, 3);
            self.sse(0x66, false, 0x0fdf, 2, i_reg); // PANDN xmm2, i_reg
            self.sse(0, false, 0x0f28, i_reg, 2);
        }
        self.arrive(to_fma);
        if root {
            if wide {
                self.number(RAX, 0x3fe0_0000_0000_0000); // 0.5_f64
                self.xmm_from(2, RAX);
                self.sse(0x66, false, 0x0f6c, 2, 2);
                self.sse(0x66, false, 0x0f59, 0, 2); // MULPD xmm0, xmm2
                self.number(RAX, 0x3ff8_0000_0000_0000); // 1.5_f64
                self.xmm_from(2, RAX);
                self.sse(0x66, false, 0x0f6c, 2, 2);
            } else {
                self.four(2, 0x3f00_0000); // 0.5_f32
                self.sse(0, false, 0x0f59, 0, 2); // MULPS xmm0, xmm2
                self.four(2, 0x3fc0_0000); // 1.5_f32
            }
        } else if wide {
            self.number(RAX, 0x4000_0000_0000_0000); // 2.0_f64
            self.xmm_from(2, RAX);
            self.sse(0x66, false, 0x0f6c, 2, 2);
        } else {
            self.four(2, 0x4000_0000); // 2.0_f32
        }
        // xmm2 = (1.5 or 2.0) - a * b (VFNMADD231PS / VFNMADD231PD)
        self.fused(wide, 0xbc, 2, 0, 1);
        self.sse(0, false, 0x0f28, 0, 2);
        self.check_vector(f);
        self.only(size, 0);
    }

    /// Patches a forward 32-bit jump inside the current buffer (body or far code).
    fn arrive_local(&mut self, from_len: usize) {
        let distance = (self.code.len() - from_len) as i32;
        self.code[from_len - 4..from_len].copy_from_slice(&distance.to_le_bytes());
    }

    /// `VCVTPH2PS dst, src` (4 half lanes -> 4 single lanes).
    fn cvt_ph2ps(&mut self, dst: Reg, src: Reg) {
        self.vex(false, 1, 2, dst, src, 0);
        self.code.extend([0x13, 0xc0 | (dst & 7) << 3 | (src & 7)]);
    }

    /// `VCVTPS2PH dst, src, 4` (4 single lanes -> 4 half lanes using MXCSR rounding mode).
    fn cvt_ps2ph(&mut self, dst: Reg, src: Reg) {
        self.vex(false, 1, 3, src, dst, 0);
        self.code.extend([0x1d, 0xc0 | (src & 7) << 3 | (dst & 7), 4]);
    }

    /// Gives up to the interpreter if any bit of `mask` is set in `ThreadContext::fpcr`.
    fn give_up_on_fpcr(&mut self, mask: u32) {
        self.rm(0, false, 0xf7, 0, Self::context(offset_of!(ThreadContext, fpcr)), false);
        self.code.extend(mask.to_le_bytes());
        self.give_up(NOT_EQUAL);
    }

    /// Compares two half-precision scalars (`FCMP Hn, Hm` or `#0.0`).
    fn compare_half(&mut self, word: u32) {
        let (n, m, zero) = (bits(word, 5, 5), bits(word, 16, 5), bit(word, 3));
        self.hold_vector(n, true);
        if !zero {
            self.hold_vector(m, true);
        }
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        self.compare_half_body(word);
    }

    /// Body of half-precision scalar compare after operands are held and FPCR is checked.
    fn compare_half_body(&mut self, word: u32) {
        let (n, m, zero) = (bits(word, 5, 5), bits(word, 16, 5), bit(word, 3));
        self.take_lane(RAX, n, 0, 1);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
        self.cvt_ph2ps(0, 0);
        if zero {
            self.zeros(1);
        } else {
            self.take_lane(RAX, m, 0, 1);
            self.sse(0x66, false, 0x0f6e, 1, RAX);
            self.cvt_ph2ps(1, 1);
        }
        let opcode = if bit(word, 4) { 0x0f2f } else { 0x0f2e };
        self.sse(0, false, opcode, 0, 1);
        self.number(RAX, Self::flag_bits(2));
        for (condition, flags) in [(4, 6), (2, 8), (10, 3)] {
            self.number(RCX, Self::flag_bits(flags));
            self.rr(false, 0x0f40 | condition, RAX, RCX);
        }
        self.store_flags(RAX);
    }

    /// `FCVT` involving half precision (`H<->S` and `H<->D`).
    fn convert_half(&mut self, n: u32, from_kind: u32, to_kind: u32) {
        self.hold_vector(n, true);
        self.give_up_on_fpcr(1 << 26); // AHP
        if from_kind == 3 {
            self.take_lane(RAX, n, 0, 1);
            self.sse(0x66, false, 0x0f6e, 1, RAX);
            self.cvt_ph2ps(0, 1);
            if to_kind == 1 {
                self.sse(0xf3, false, 0x0f5a, 0, 0); // CVTSS2SD
                self.check_number(Double);
            } else {
                self.check_number(Single);
            }
        } else if from_kind == 1 {
            // Double -> Half via exact round-to-odd f64 -> f32 -> f16 (no double rounding).
            self.number_of(0, n, Double);
            self.sse(0x66, true, 0x0f7e, 0, RAX);
            self.rr(true, 0x03, RAX, RAX); // 2 * |x|
            self.code.extend([0x74, 0]);
            let is_zero = self.code.len();
            // Allow normal f16 range (2^-14, 2^120) plus +Inf so CVTPD2PS never overflows finite f64
            // to Inf (which would mis-round under RZ/RM) or underflows to subnormal f32.
            self.number(RCX, 0x7ff0_0000_0000_0000_u64 << 1);
            self.rr(true, 0x3b, RAX, RCX);
            self.code.extend([0x74, 0]);
            let is_inf = self.code.len();
            self.number(RCX, 0x3f10_0000_0000_0001_u64 << 1);
            self.rr(true, 0x2b, RAX, RCX);
            self.number(RCX, (0x4770_0000_0000_0000_u64 - 0x3f10_0000_0000_0001) << 1);
            self.rr(true, 0x3b, RAX, RCX);
            self.give_up(ABOVE);
            let done = self.code.len();
            self.code[is_zero - 1] = (done - is_zero) as u8;
            self.code[is_inf - 1] = (done - is_inf) as u8;
            self.f64_rto_to_f32();
            self.cvt_ps2ph(0, 0);
            self.sse(0x66, false, 0x0f7e, 0, RAX);
            self.rr(false, 0x0fb7, RAX, RAX);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
        } else {
            self.number_of(1, n, Single);
            self.sse(0x66, false, 0x0f7e, 1, RAX);
            self.ri(false, 4, RAX, 0x7fff_ffff); // |x|
            // Allow 0.0 or 0x3880_0000 < |x| <= 0x7f80_0000 (normal/overflow f16, no NaN/subnormal f16).
            self.rr(false, 0x85, RAX, RAX);
            self.code.extend([0x74, 0]);
            let is_zero = self.code.len();
            self.ri(false, 5, RAX, 0x3880_0001);
            self.ri(false, 7, RAX, 0x7f80_0000 - 0x3880_0001);
            self.give_up(ABOVE);
            self.code[is_zero - 1] = (self.code.len() - is_zero) as u8;
            self.cvt_ps2ph(0, 1);
            self.sse(0x66, false, 0x0f7e, 0, RAX);
            self.rr(false, 0x0fb7, RAX, RAX);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
        }
    }

    /// Scalar half-precision `FADD`, `FSUB`, `FMUL`, `FDIV`.
    fn half_binary_scalar(&mut self, op: Op, n: u32, m: u32) {
        self.hold_vector(n, true);
        self.hold_vector(m, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        self.take_lane(RAX, n, 0, 1);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
        self.cvt_ph2ps(0, 0);
        self.take_lane(RAX, m, 0, 1);
        self.sse(0x66, false, 0x0f6e, 1, RAX);
        self.cvt_ph2ps(1, 1);
        let opcode = match op {
            Op::FaddScalar => 0x0f58,
            Op::FsubScalar => 0x0f5c,
            Op::FdivScalar => 0x0f5e,
            _ => 0x0f59,
        };
        self.sse(0xf3, false, opcode, 0, 1);
        self.sse(0x66, false, 0x0f7e, 0, RAX);
        self.ri(false, 4, RAX, 0x7fff_ffff);
        self.rr(false, 0x85, RAX, RAX);
        self.code.extend([0x74, 0]);
        let is_zero = self.code.len();
        self.ri(false, 5, RAX, 0x3880_0001);
        self.ri(false, 7, RAX, 0x7f80_0000 - 0x3880_0001);
        self.give_up(ABOVE);
        self.code[is_zero - 1] = (self.code.len() - is_zero) as u8;
        self.cvt_ps2ph(0, 0);
        self.sse(0x66, false, 0x0f7e, 0, RAX);
        self.rr(false, 0x0fb7, RAX, RAX);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
    }

    /// Vector/scalar half-precision `FADD`, `FSUB`, `FMUL`, `FDIV`, `FABD`, `FMULX`.
    fn half_binary_vector(&mut self, op: Op, word: u32) {
        let (n, m, q, one) = (bits(word, 5, 5), bits(word, 16, 5), bit(word, 30), bit(word, 28));
        self.hold_vector(n, true);
        self.hold_vector(m, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let opcode = match op {
            Op::Fadd => 0x0f58,
            Op::Fsub | Op::Fabd => 0x0f5c,
            Op::Fdiv => 0x0f5e,
            _ => 0x0f59,
        };
        if one {
            self.take_lane(RAX, n, 0, 1);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            self.cvt_ph2ps(0, 0);
            self.take_lane(RAX, m, 0, 1);
            self.sse(0x66, false, 0x0f6e, 1, RAX);
            self.cvt_ph2ps(1, 1);
            if op == Op::Fmulx {
                self.check_finite_vector(0, Single);
                self.check_finite_vector(1, Single);
            }
            self.sse(0xf3, false, opcode, 0, 1);
            self.check_half_1s();
            self.cvt_ps2ph(0, 0);
            self.sse(0x66, false, 0x0f7e, 0, RAX);
            self.rr(false, 0x0fb7, RAX, RAX);
            if op == Op::Fabd {
                self.ri(false, 4, RAX, 0x7fff);
            }
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            return;
        }
        let halves = if q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            let at = 8 * half;
            self.get(0, n, at, 8);
            self.get(1, m, at, 8);
            self.cvt_ph2ps(0, 0);
            self.cvt_ph2ps(1, 1);
            if op == Op::Fmulx {
                self.check_finite_vector(0, Single);
                self.check_finite_vector(1, Single);
            }
            self.sse(0, false, opcode, 0, 1);
            self.check_half_4s();
            self.cvt_ps2ph(0, 0);
            if op == Op::Fabd {
                self.number(RAX, 0x7fff_7fff_7fff_7fff);
                self.xmm_from(1, RAX);
                self.sse(0x66, false, 0x0fdb, 0, 1);
            }
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX); // save low 4 half lanes in RDX
                low_saved = true;
            }
        }
        if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0); // PUNPCKLQDQ xmm1, xmm0
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            self.only(8, 0);
        }
    }

    /// Fast cold-code NaN handler: handles default-NaN (`FPCR.DN == 1`) and non-SNaN propagation (`FPCR.DN == 0`)
    /// directly in x86-64 without calling `outside`. Falls through to `outside` on `FLT_MIN` or SNaN operands.
    fn allow_nan(&mut self, op: Op, word: u32, back: i64) {
        let double = bit(word, 22);
        let first = WORD_NUMBERS + if double { 6 } else { 0 };
        let (map, greater, equal) = if double { (2, 0x37, 0x29) } else { (1, 0x66, 0x76) };
        let mut fail = Vec::new();
        // Bail to outside if any lane is FLT_MIN / DBL_MIN (tininess before/after rounding).
        self.with_table(1, 0xdb, 2, 0, first);
        self.with_table(map, equal, 2, 2, first + 4);
        self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xd2]); // PTEST xmm2, xmm2
        self.code.extend([0x0f, 0x85, 0, 0, 0, 0]);
        fail.push(self.code.len());

        // Check FPCR.DN (bit 25).
        self.rm(0, false, 0xf7, 0, Self::context(offset_of!(ThreadContext, fpcr)), false);
        self.code.extend((1_u32 << 25).to_le_bytes());
        self.code.extend([0x0f, 0x84, 0, 0, 0, 0]);
        let to_prop = self.code.len();

        // DN == 1: replace every NaN lane with +QNaN.
        self.sse(0, false, 0x0f28, 1, 0);
        self.sse(if double { 0x66 } else { 0 }, false, 0x0fc2, 1, 1);
        self.byte(3);
        if double {
            self.number(RAX, 0x7ff8_0000_0000_0000);
            self.xmm_from(2, RAX);
            self.sse(0x66, false, 0x0f6c, 2, 2);
        } else {
            self.four(2, 0x7fc0_0000);
        }
        self.sse(0x66, false, 0x0fdb, 2, 1);
        self.sse(0x66, false, 0x0fdf, 1, 0);
        self.sse(0x66, false, 0x0feb, 1, 2);
        self.sse(0, false, 0x0f28, 0, 1);
        self.byte(0xe9);
        self.distance(back);

        // DN == 0: fast-path when no operand lane has an SNaN.
        self.arrive_local(to_prop);
        let scalar_op = matches!(
            op,
            Op::FaddScalar
                | Op::FsubScalar
                | Op::FmulScalar
                | Op::FnmulScalar
                | Op::FdivScalar
                | Op::FsqrtScalar
        ) || (matches!(op, Op::Fabd | Op::FmulElement) && bit(word, 28));
        let size = match (scalar_op, double, bit(word, 30)) {
            (true, true, _) => 8,
            (true, false, _) => 4,
            (false, _, true) => 16,
            (false, _, false) => 8,
        };
        let (n, m) = (bits(word, 5, 5), bits(word, 16, 5));
        let unary = matches!(op, Op::Fsqrt | Op::FsqrtScalar);
        self.zeros(1); // xmm1 accumulates op_nan mask across operands
        let ops = [n, m];
        for (idx, &guest) in ops[..if unary { 1 } else { 2 }].iter().enumerate() {
            let held = VECTORS
                .into_iter()
                .find(|&r| self.held.vectors[r as usize].is_some_and(|held| held.guest == guest));
            if op == Op::FmulElement && idx == 1 {
                let elem = if double {
                    bits(word, 11, 1)
                } else {
                    bits(word, 11, 1) << 1 | bits(word, 21, 1)
                };
                if let Some(reg) = held {
                    self.sse(0x66, false, 0x0f70, 2, reg);
                    self.byte(if double { 0x44 + 0xaa * elem as u8 } else { 0x55 * elem as u8 });
                } else {
                    self.load_vector(2, 16, Self::v(guest));
                    self.sse(0x66, false, 0x0f70, 2, 2);
                    self.byte(if double { 0x44 + 0xaa * elem as u8 } else { 0x55 * elem as u8 });
                }
                self.only(size, 2);
            } else if let Some(reg) = held {
                self.sse(0, false, 0x0f28, 2, reg);
                self.only(size, 2);
            } else {
                self.load_vector(2, size, Self::v(guest));
            }
            self.with_table(1, 0xdb, 2, 2, first); // |op|
            self.with_table(map, greater, 3, 2, first + 2); // is_nan = |op| > +Inf
            self.sse(0x66, false, 0x0feb, 1, 3); // op_nan |= is_nan
            // |op| is SNaN iff is_nan && (qnan > |op|), using VPCMPGT with +QNaN!
            if double {
                self.number(RAX, 0x7ff8_0000_0000_0000);
                self.xmm_from(3, RAX);
                self.sse(0x66, false, 0x0f6c, 3, 3);
                self.code.extend([0x66, 0x0f, 0x38, 0x37, 0xda]); // PCMPGTQ xmm3, xmm2 (qnan > |op|)
            } else {
                self.four(3, 0x7fc0_0000);
                self.sse(0x66, false, 0x0f66, 3, 2); // PCMPGTD xmm3, xmm2 (qnan > |op|)
            }
            self.with_table(map, greater, 2, 2, first + 2); // xmm2 = is_nan
            self.sse(0x66, false, 0x0fdb, 3, 2); // is_snan = is_nan & (qnan > |op|)
            self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xdb]); // PTEST xmm3, xmm3
            self.code.extend([0x0f, 0x85, 0, 0, 0, 0]);
            fail.push(self.code.len());
        }
        // Clear sign bit of any newly generated NaN lane (res_nan & ~op_nan).
        self.sse(0, false, 0x0f28, 2, 0);
        self.sse(if double { 0x66 } else { 0 }, false, 0x0fc2, 2, 2);
        self.byte(3); // xmm2 = res_nan
        self.sse(0x66, false, 0x0fdf, 1, 2); // xmm1 = ~op_nan & res_nan (generated_nan)
        if double {
            self.number(RAX, 1 << 63);
            self.xmm_from(3, RAX);
            self.sse(0x66, false, 0x0f6c, 3, 3);
        } else {
            self.four(3, 0x8000_0000);
        }
        self.sse(0x66, false, 0x0fdb, 1, 3); // sign bit of generated NaN lanes only
        self.sse(0x66, false, 0x0fdf, 1, 0); // xmm1 = ~mask & xmm0
        self.sse(0, false, 0x0f28, 0, 1);
        self.byte(0xe9);
        self.distance(back);

        for from in fail {
            self.arrive_local(from);
        }
    }

    /// Checks that the single `f32` in lane 0 of `XMM0` is `0.0` or in `(HALF_MIN, +Inf]` (no NaN,
    /// no subnormal `f16`). Clobbers `RAX`.
    fn check_half_1s(&mut self) {
        if self.around.fast_fp {
            return;
        }
        self.sse(0x66, false, 0x0f7e, 0, RAX);
        self.ri(false, 4, RAX, 0x7fff_ffff);
        self.rr(false, 0x85, RAX, RAX);
        self.code.extend([0x74, 0]);
        let is_zero = self.code.len();
        self.ri(false, 5, RAX, 0x3880_0001);
        self.ri(false, 7, RAX, 0x7f80_0000 - 0x3880_0001);
        self.give_up(ABOVE);
        self.code[is_zero - 1] = (self.code.len() - is_zero) as u8;
    }

    /// Checks that all 4 `f32` lanes in `XMM0` are `0.0` or in `(HALF_MIN, +Inf]` (no NaN, no
    /// subnormal `f16`). Clobbers `XMM1..3`, `RAX`.
    fn check_half_4s(&mut self) {
        if self.around.fast_fp {
            return;
        }
        self.with_table(1, 0xdb, 2, 0, WORD_NUMBERS); // |res|
        self.with_table(1, 0x66, 3, 2, WORD_NUMBERS + 2); // |res| > +Inf (NaN)
        self.four(1, 0x3880_0000);
        self.sse(0x66, false, 0x0f66, 1, 2); // 0x3880_0000 > |res|
        self.sse(0x66, false, 0x0fdb, 1, 2); // non-zero where 0 < |res| < 0x3880_0000
        self.sse(0x66, false, 0x0feb, 3, 1);
        self.four(1, 0x3880_0000);
        self.sse(0x66, false, 0x0f76, 1, 2); // |res| == 0x3880_0000 (HALF_MIN)
        self.sse(0x66, false, 0x0feb, 3, 1);
        self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xdb]); // PTEST xmm3, xmm3
        self.give_up(NOT_EQUAL);
    }

    /// Half-precision `FMUL` / `FMULX` by element (`H`, `4H`, `8H`).
    fn half_mul_element(&mut self, op: Op, word: u32) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let (reg_m, index) = (m & 15, bits(word, 11, 1) << 2 | bits(word, 21, 1) << 1 | m >> 4);
        let (one, q) = (bit(word, 28), bit(word, 30));
        self.hold_vector(n, true);
        self.hold_vector(reg_m, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        if one {
            self.take_lane(RAX, n, 0, 1);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            self.cvt_ph2ps(0, 0);
            self.take_lane(RAX, reg_m, 2 * index, 1);
            self.sse(0x66, false, 0x0f6e, 1, RAX);
            self.cvt_ph2ps(1, 1);
            if op == Op::FmulxElement {
                self.check_finite_vector(0, Single);
                self.check_finite_vector(1, Single);
            }
            self.sse(0xf3, false, 0x0f59, 0, 1);
            self.check_half_1s();
            self.cvt_ps2ph(0, 0);
            self.sse(0x66, false, 0x0f7e, 0, RAX);
            self.rr(false, 0x0fb7, RAX, RAX);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            self.set_number(d, 0, 4);
            return;
        }
        let halves = if q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            self.get(0, n, 8 * half, 8);
            self.cvt_ph2ps(0, 0);
            self.take_lane(RAX, reg_m, 2 * index, 1);
            self.sse(0x66, false, 0x0f6e, 1, RAX);
            self.cvt_ph2ps(1, 1);
            self.sse(0x66, false, 0x0f70, 1, 1);
            self.byte(0); // broadcast lane 0 to all 4 lanes
            if op == Op::FmulxElement {
                self.check_finite_vector(0, Single);
                self.check_finite_vector(1, Single);
            }
            self.sse(0, false, 0x0f59, 0, 1);
            self.check_half_4s();
            self.cvt_ps2ph(0, 0);
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0);
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            self.only(8, 0);
        }
        self.set_number(d, 0, 16);
    }

    /// Scalar half-precision `FMAX`, `FMIN`, `FMAXNM`, `FMINNM`.
    fn half_extreme_scalar(&mut self, op: Op, n: u32, m: u32) {
        self.hold_vector(n, true);
        self.hold_vector(m, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let max = matches!(op, Op::FmaxScalar | Op::FmaxnmScalar);
        self.take_lane(RAX, n, 0, 1);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
        self.cvt_ph2ps(0, 0);
        self.take_lane(RAX, m, 0, 1);
        self.sse(0x66, false, 0x0f6e, 1, RAX);
        self.cvt_ph2ps(1, 1);
        self.sse(0, false, 0x0f2e, 0, 1);
        self.give_up(PARITY); // for NaN
        self.code.extend([0x75, 5]);
        self.sse(0, false, if max { 0x0f54 } else { 0x0f56 }, 0, 1);
        self.code.extend([0xeb, 4]);
        self.sse(0xf3, false, if max { 0x0f5f } else { 0x0f5d }, 0, 1);
        self.cvt_ps2ph(0, 0);
        self.sse(0x66, false, 0x0f7e, 0, RAX);
        self.rr(false, 0x0fb7, RAX, RAX);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
    }

    /// Vector half-precision `FMAX`, `FMIN`, `FMAXNM`, `FMINNM` (`4H` and `8H`).
    fn half_extreme_vector(&mut self, op: Op, word: u32) {
        let (n, m, q) = (bits(word, 5, 5), bits(word, 16, 5), bit(word, 30));
        let max = matches!(op, Op::Fmax | Op::Fmaxnm);
        self.hold_vector(n, true);
        self.hold_vector(m, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let halves = if q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            let at = 8 * half;
            self.get(0, n, at, 8);
            self.get(1, m, at, 8);
            self.cvt_ph2ps(0, 0);
            self.cvt_ph2ps(1, 1);
            self.sse(0, false, 0x0f28, 2, 0);
            self.sse(0, false, 0x0fc2, 2, 1); // CMPUNORDPS
            self.byte(3);
            self.sse(0, false, 0x0f50, RAX, 2);
            self.rr(false, 0x85, RAX, RAX);
            self.give_up(NOT_EQUAL);
            let opcode = if max { 0x0f5f } else { 0x0f5d };
            self.sse(0, false, 0x0f28, 2, 1);
            self.sse(0, false, opcode, 2, 0);
            self.sse(0, false, opcode, 0, 1);
            self.sse(0, false, if max { 0x0f54 } else { 0x0f56 }, 0, 2);
            self.cvt_ps2ph(0, 0);
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0);
            self.sse(0, false, 0x0f28, 0, 1);
        }
    }

    /// Loads operand `guest` (`size` bytes) into `dst` during cold code, optionally flushing denormals.
    fn load_cold_operand(&mut self, dst: Reg, guest: u32, size: u32, flush: Option<bool>) {
        let held = VECTORS
            .into_iter()
            .find(|&r| self.held.vectors[r as usize].is_some_and(|held| held.guest == guest));
        if let Some(reg) = held {
            self.sse(0, false, 0x0f28, dst, reg);
            self.only(size, dst);
        } else {
            self.load_vector(dst, size, Self::v(guest));
        }
        if let Some(double) = flush {
            self.flush_denormals(dst, double);
        }
    }

    /// Blends `val` into `XMM0` wherever `mask` has all-1s (`XMM0 = (mask & val) | (~mask & XMM0)`).
    /// Clobbers `val` and `mask`.
    fn blend_into_xmm0(&mut self, val: Reg, mask: Reg) {
        self.sse(0x66, false, 0x0fdb, val, mask);
        self.sse(0x66, false, 0x0fdf, mask, 0);
        self.sse(0x66, false, 0x0feb, mask, val);
        self.sse(0, false, 0x0f28, 0, mask);
    }

    /// Cold-code NaN handler for vector `FMAX`, `FMIN`, `FMAXNM`, `FMINNM` (single and double).
    /// Handles all non-SNaN QNaN lanes inline without calling `outside`.
    fn allow_extreme_nan(&mut self, op: Op, word: u32, back: i64) {
        let double = bit(word, 22);
        let size = if bit(word, 30) { 16 } else { 8 };
        let (n, m) = (bits(word, 5, 5), bits(word, 16, 5));
        let number = matches!(op, Op::Fmaxnm | Op::Fminnm);
        let first = WORD_NUMBERS + if double { 6 } else { 0 };
        let (map, greater) = if double { (2, 0x37) } else { (1, 0x66) };
        let mut fail = Vec::new();

        // Bail to outside if either operand contains an SNaN.
        for guest in [n, m] {
            self.load_cold_operand(2, guest, size, None);
            self.with_table(1, 0xdb, 2, 2, first); // |op|
            if double {
                self.number(RAX, 0x7ff8_0000_0000_0000);
                self.xmm_from(3, RAX);
                self.sse(0x66, false, 0x0f6c, 3, 3);
                self.code.extend([0x66, 0x0f, 0x38, 0x37, 0xda]); // PCMPGTQ xmm3, xmm2
            } else {
                self.four(3, 0x7fc0_0000);
                self.sse(0x66, false, 0x0f66, 3, 2); // PCMPGTD xmm3, xmm2
            }
            self.with_table(map, greater, 2, 2, first + 2); // is_nan
            self.sse(0x66, false, 0x0fdb, 3, 2); // is_snan
            self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xdb]);
            self.code.extend([0x0f, 0x85, 0, 0, 0, 0]);
            fail.push(self.code.len());
        }

        let vector = if double { 0x66 } else { 0 };
        let max = matches!(op, Op::Fmax | Op::Fmaxnm);
        // Compute FMAX/FMIN for all non-NaN lanes by replacing NaN lanes in a and b with 0.0 first,
        // so x86 MAXPS/MINPS never sees a QNaN (which would falsely set MXCSR.IE).
        self.load_cold_operand(0, n, size, None);
        self.sse(0, false, 0x0f28, 2, 0);
        self.sse(vector, false, 0x0fc2, 2, 2);
        self.byte(3); // a_nan
        self.sse(0x66, false, 0x0fdf, 2, 0); // ~a_nan & a
        self.sse(0, false, 0x0f28, 0, 2);
        self.load_cold_operand(1, m, size, None);
        self.sse(0, false, 0x0f28, 2, 1);
        self.sse(vector, false, 0x0fc2, 2, 2);
        self.byte(3); // b_nan
        self.sse(0x66, false, 0x0fdf, 2, 1); // ~b_nan & b
        self.sse(0, false, 0x0f28, 1, 2);
        let opcode = if max { 0x0f5f } else { 0x0f5d };
        self.sse(0, false, 0x0f28, 2, 1);
        self.sse(vector, false, opcode, 2, 0);
        self.sse(vector, false, opcode, 0, 1);
        self.sse(0, false, if max { 0x0f54 } else { 0x0f56 }, 0, 2);
        self.flush_denormals(0, double);

        if !number {
            // FMAX / FMIN: check FPCR.DN.
            self.rm(0, false, 0xf7, 0, Self::context(offset_of!(ThreadContext, fpcr)), false);
            self.code.extend((1_u32 << 25).to_le_bytes());
            self.code.extend([0x0f, 0x84, 0, 0, 0, 0]);
            let to_prop = self.code.len();
            // DN == 1: any lane with a_nan | b_nan gets +QNaN.
            self.load_cold_operand(1, n, size, None);
            self.sse(0, false, 0x0f28, 2, 1);
            self.sse(vector, false, 0x0fc2, 2, 2);
            self.byte(3);
            self.load_cold_operand(1, m, size, None);
            self.sse(vector, false, 0x0fc2, 1, 1);
            self.byte(3);
            self.sse(0x66, false, 0x0feb, 2, 1);
            if double {
                self.number(RAX, 0x7ff8_0000_0000_0000);
                self.xmm_from(1, RAX);
                self.sse(0x66, false, 0x0f6c, 1, 1);
            } else {
                self.four(1, 0x7fc0_0000);
            }
            self.blend_into_xmm0(1, 2);
            self.byte(0xe9);
            self.distance(back);

            // DN == 0: take b where b is NaN, then overwrite with a where a is NaN.
            self.arrive_local(to_prop);
            for guest in [m, n] {
                self.load_cold_operand(1, guest, size, None);
                self.sse(0, false, 0x0f28, 2, 1);
                self.sse(vector, false, 0x0fc2, 2, 2);
                self.byte(3);
                self.blend_into_xmm0(1, 2);
            }
            self.byte(0xe9);
            self.distance(back);
        } else {
            // FMAXNM / FMINNM: prefer non-NaN operand (flushed under FZ), else propagate NaN / +QNaN.
            // 1. Where a is NaN and b is not NaN -> take b (flushed).
            self.load_cold_operand(3, n, size, None);
            self.sse(vector, false, 0x0fc2, 3, 3);
            self.byte(3); // xmm3 = a_nan
            self.load_cold_operand(2, m, size, Some(double)); // xmm2 = b (flushed)
            self.sse(0, false, 0x0f28, 1, 2);
            self.sse(vector, false, 0x0fc2, 1, 1);
            self.byte(3); // xmm1 = b_nan
            self.sse(0x66, false, 0x0fdf, 1, 3); // xmm1 = ~b_nan & a_nan
            self.blend_into_xmm0(2, 1);

            // 2. Where b is NaN and a is not NaN -> take a (flushed).
            self.load_cold_operand(2, m, size, None);
            self.sse(vector, false, 0x0fc2, 2, 2);
            self.byte(3); // xmm2 = b_nan
            self.load_cold_operand(1, n, size, Some(double)); // xmm1 = a (flushed)
            self.sse(0, false, 0x0f28, 3, 1);
            self.sse(vector, false, 0x0fc2, 3, 3);
            self.byte(3); // xmm3 = a_nan
            self.sse(0x66, false, 0x0fdf, 3, 2); // xmm3 = ~a_nan & b_nan
            self.blend_into_xmm0(1, 3);

            // 3. Where both a and b are NaN -> take +QNaN if DN == 1 else a.
            self.load_cold_operand(1, n, size, None);
            self.sse(0, false, 0x0f28, 3, 1);
            self.sse(vector, false, 0x0fc2, 3, 3);
            self.byte(3); // xmm3 = a_nan
            self.load_cold_operand(2, m, size, None);
            self.sse(vector, false, 0x0fc2, 2, 2);
            self.byte(3); // xmm2 = b_nan
            self.sse(0x66, false, 0x0fdb, 3, 2); // xmm3 = a_nan & b_nan
            self.rm(0, false, 0xf7, 0, Self::context(offset_of!(ThreadContext, fpcr)), false);
            self.code.extend((1_u32 << 25).to_le_bytes());
            self.code.extend([0x0f, 0x84, 0, 0, 0, 0]);
            let keep_a = self.code.len();
            if double {
                self.number(RAX, 0x7ff8_0000_0000_0000);
                self.xmm_from(1, RAX);
                self.sse(0x66, false, 0x0f6c, 1, 1);
            } else {
                self.four(1, 0x7fc0_0000);
            }
            self.arrive_local(keep_a);
            self.blend_into_xmm0(1, 3);
            self.byte(0xe9);
            self.distance(back);
        }

        for from in fail {
            self.arrive_local(from);
        }
    }

    /// Converts signed or unsigned 64-bit integer in `RAX` to `f` (`Single` or `Double`) in `XMM0`
    /// and scales by `2^(-fraction)`. Exact for all inputs and all 4 rounding modes.
    fn convert_int_scaled(&mut self, f: Format, long: bool, unsigned: bool, fraction: u32) {
        let wide = f == Double;
        let scalar = f.scalar();
        let scale_const = |exp_shift: i32| -> u64 {
            if wide {
                ((1023 + exp_shift) as u64) << 52
            } else {
                u64::from(((127 + exp_shift) as u32) << 23)
            }
        };
        if unsigned && long {
            self.rr(true, 0x85, RAX, RAX);
            self.code.extend([0x0f, 0x88, 0, 0, 0, 0]); // JS big
            let to_big = self.code.len();
            self.sse(0, false, 0x0f57, 0, 0);
            self.sse(scalar, true, 0x0f2a, 0, RAX);
            self.number(RCX, scale_const(-(fraction as i32)));
            self.sse(0x66, wide, 0x0f6e, 1, RCX);
            self.sse(scalar, false, 0x0f59, 0, 1);
            self.code.extend([0xe9, 0, 0, 0, 0]); // JMP done
            let to_done = self.code.len();
            self.arrive_local(to_big);
            // Round-to-odd shift right by 1 so bit 0 acts as sticky bit (exact in all rounding modes).
            self.mov(true, RCX, RAX);
            self.shift(true, 5, RAX, 1);
            self.ri(false, 4, RCX, 1);
            self.rr(true, 0x0b, RAX, RCX);
            self.sse(0, false, 0x0f57, 0, 0);
            self.sse(scalar, true, 0x0f2a, 0, RAX);
            self.number(RCX, scale_const(1 - fraction as i32));
            self.sse(0x66, wide, 0x0f6e, 1, RCX);
            self.sse(scalar, false, 0x0f59, 0, 1);
            self.arrive_local(to_done);
        } else {
            let wide_cvt = if unsigned {
                self.mov(false, RAX, RAX);
                true
            } else {
                long
            };
            self.sse(0, false, 0x0f57, 0, 0);
            self.sse(scalar, wide_cvt, 0x0f2a, 0, RAX);
            self.number(RCX, scale_const(-(fraction as i32)));
            self.sse(0x66, wide, 0x0f6e, 1, RCX);
            self.sse(scalar, false, 0x0f59, 0, 1);
        }
    }

    /// Scalar `SCVTF` / `UCVTF` from fixed-point GPR (`Wn`/`Xn`) to `Sd`, `Dd`, or `Hd`.
    fn cvtf_fixed(&mut self, word: u32, general: Option<Reg>) {
        let (long, kind, unsigned) = (bit(word, 31), bits(word, 22, 2), bit(word, 16));
        let fraction = 64 - bits(word, 10, 6);
        let from = general.unwrap_or_else(|| self.x(31, RAX));
        self.mov(true, RAX, from);
        if kind != 3 {
            self.convert_int_scaled(
                if kind == 1 { Double } else { Single },
                long,
                unsigned,
                fraction,
            );
            return;
        }
        // Half precision: convert exact integer -> f64 -> scale -> f32 (only if exact in f32) -> f16.
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        if long {
            if unsigned {
                self.mov(true, RCX, RAX);
                self.shift(true, 5, RCX, 53);
                self.give_up(NOT_EQUAL);
            } else {
                self.mov(true, RCX, RAX);
                self.shift(true, 7, RCX, 52);
                self.ri(true, 0, RCX, 1); // -1 -> 0, 0 -> 1
                self.ri(true, 7, RCX, 1);
                self.give_up(ABOVE);
            }
        }
        self.convert_int_scaled(Double, long, unsigned, fraction);
        self.sse(0x66, true, 0x0f7e, 0, RAX);
        self.mov(true, RCX, RAX);
        self.rr(true, 0x03, RCX, RCX); // 2 * |val_f64|
        self.code.extend([0x0f, 0x84, 0, 0, 0, 0]); // JZ zero
        let is_zero = self.code.len();
        // Require |val_f64| > 2^-14 (normal f16) and exact representability in f32 (low 29 bits zero).
        self.number(RDX, 0x3f10_0000_0000_0000_u64 << 1);
        self.rr(true, 0x3b, RCX, RDX);
        self.give_up(6); // JBE (<= 2^-14, subnormal or HALF_MIN)
        self.ri(false, 4, RAX, 0x1fff_ffff);
        self.give_up(NOT_EQUAL);
        self.arrive_local(is_zero);
        self.sse(0xf2, false, 0x0f5a, 0, 0); // CVTSD2SS
        self.cvt_ps2ph(0, 0);
        self.sse(0x66, false, 0x0f7e, 0, RAX);
        self.rr(false, 0x0fb7, RAX, RAX);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
    }

    /// Vector/scalar `SCVTF` / `UCVTF` from fixed-point vector register (`Single` and `Double`).
    fn cvtf_fixed_vector(&mut self, word: u32) {
        let (d, n, number, unsigned) =
            (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 7), bit(word, 29));
        let (one, q) = (bit(word, 28), bit(word, 30));
        if number < 64 {
            // Single precision (1S / 2S / 4S).
            let fraction = 64 - number;
            let size = if one {
                4
            } else if q {
                16
            } else {
                8
            };
            self.get(0, n, 0, size);
            if unsigned {
                self.sse(0, false, 0x0f28, 1, 0);
                self.code.extend([0x66, 0x0f, 0x72, 0xd1, 16]);
                self.four(2, 0xffff);
                self.sse(0x66, false, 0x0fdb, 0, 2);
                self.sse(0, false, 0x0f5b, 0, 0);
                self.sse(0, false, 0x0f5b, 1, 1);
                self.four(2, 0x4780_0000);
                self.sse(0, false, 0x0f59, 1, 2);
                self.sse(0, false, 0x0f58, 0, 1);
            } else {
                self.sse(0, false, 0x0f5b, 0, 0);
            }
            self.four(1, u64::from((127 - fraction) << 23));
            self.sse(0, false, 0x0f59, 0, 1);
            self.only(size, 0);
            self.set_number(d, 0, if one { 4 } else { 16 });
        } else {
            // Double precision (1D / 2D).
            let fraction = 128 - number;
            let lanes = if one { 1 } else { 2 };
            self.zeros(2);
            for lane in 0..lanes {
                self.take_lane(RAX, n, 8 * lane, 3);
                self.convert_int_scaled(Double, true, unsigned, fraction);
                if lane == 0 {
                    self.sse(0, false, 0x0f28, 2, 0);
                } else {
                    self.sse(0x66, false, 0x0f6c, 2, 0);
                }
            }
            self.set_number(d, 2, if one { 8 } else { 16 });
        }
    }

    /// Scalar `FCVTZS` / `FCVTZU` to fixed-point GPR (`Single` and `Double`).
    fn fcvt_fixed(&mut self, word: u32, f: Format) {
        let (d, n) = (bits(word, 0, 5), bits(word, 5, 5));
        let (long, unsigned) = (bit(word, 31), bit(word, 16));
        let fraction = 64 - bits(word, 10, 6);
        let (scalar, wide) = (f.scalar(), f == Double);
        self.number_of(0, n, f);
        self.rm(
            scalar,
            false,
            0x0f59,
            0,
            Self::table(WORD_NUMBERS + if wide { 16 } else { 14 }),
            false,
        );
        // Check that `a` is strictly within the representable fixed-point range before scaling,
        // so `a * 2^fraction` cannot overflow float or pollute MXCSR flags.
        let int_bits = if long {
            63
        } else if unsigned {
            32
        } else {
            31
        };
        let limit_exp = (if wide { 1023_i32 } else { 127_i32 }) + int_bits - fraction as i32;
        let limit =
            if wide { (limit_exp as u64) << 52 } else { u64::from((limit_exp as u32) << 23) };
        self.sse(0x66, wide, 0x0f7e, 0, RAX);
        if unsigned {
            // Allow +0.0, -0.0, or 0 <= a < 2^(int_bits - fraction) (rejects negative, NaN, Inf, overflow).
            self.mov(wide, RCX, RAX);
            self.rr(wide, 0x03, RCX, RCX); // 2 * |a| == 0 for +/-0.0
            self.code.extend([0x0f, 0x84, 0, 0, 0, 0]);
            let is_zero = self.code.len();
            self.number(RCX, limit);
            self.rr(wide, 0x3b, RAX, RCX);
            self.give_up(ABOVE_OR_EQUAL);
            self.arrive_local(is_zero);
        } else {
            self.mov(wide, RCX, RAX);
            self.rr(wide, 0x03, RCX, RCX); // 2 * |a|
            self.number(RDX, limit << 1);
            self.rr(wide, 0x3b, RCX, RDX);
            self.give_up(ABOVE_OR_EQUAL);
        }
        let scale =
            if wide { ((1023 + fraction) as u64) << 52 } else { u64::from((127 + fraction) << 23) };
        self.number(RCX, scale);
        self.sse(0x66, wide, 0x0f6e, 1, RCX);
        self.sse(scalar, false, 0x0f59, 0, 1);
        self.sse(scalar, long || unsigned, 0x0f2c, RAX, 0);
        let to = self.result(d);
        self.mov(long, to, RAX);
    }

    /// Gives up if any lane in `reg` is Inf or NaN (`|x| > max_finite`). Clobbers `XMM2`, `XMM3`, `RAX`.
    fn check_finite_vector(&mut self, reg: Reg, f: Format) {
        let double = f == Double;
        let first = WORD_NUMBERS + if double { 6 } else { 0 };
        self.with_table(1, 0xdb, 2, reg, first); // |x|
        if double {
            self.number(RAX, 0x7fef_ffff_ffff_ffff);
            self.xmm_from(3, RAX);
            self.sse(0x66, false, 0x0f6c, 3, 3);
            self.code.extend([0x66, 0x0f, 0x38, 0x37, 0xd3]); // PCMPGTQ xmm2, xmm3
        } else {
            self.four(3, 0x7f7f_ffff);
            self.sse(0x66, false, 0x0f66, 2, 3); // PCMPGTD xmm2, xmm3
        }
        self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xd2]); // PTEST xmm2, xmm2
        self.give_up(NOT_EQUAL);
    }

    /// Vector round-away-from-zero (`FRINTA`): rounds finite lanes in `XMM0` into `XMM1`,
    /// preserving `XMM0` and sign of zero. Clobbers `XMM2`, `XMM3`, `RAX`.
    fn round_away_vector(&mut self, f: Format) {
        let wide = f == Double;
        let vector = f.vector();
        let round_op = if wide { 0x09 } else { 0x08 };
        self.code.extend([0x66, 0x0f, 0x3a, round_op, 0xc8, 11]); // ROUNDPS/PD xmm1, xmm0, 11
        self.sse(0, false, 0x0f28, 2, 0);
        self.sse(vector, false, 0x0f5c, 2, 1); // SUBPS/PD xmm2, xmm1
        self.sse(vector, false, 0x0f58, 2, 2); // ADDPS/PD xmm2, xmm2
        self.code.extend([0x66, 0x0f, 0x3a, round_op, 0xd2, 11]); // ROUNDPS/PD xmm2, xmm2, 11
        self.sse(vector, false, 0x0f58, 1, 2); // ADDPS/PD xmm1, xmm2
        if wide {
            self.number(RAX, 1 << 63);
            self.xmm_from(2, RAX);
            self.sse(0x66, false, 0x0f6c, 2, 2);
        } else {
            self.four(2, 0x8000_0000);
        }
        self.sse(0, false, 0x0f28, 3, 2);
        self.sse(0, false, 0x0f54, 3, 0); // sign of xmm0
        self.sse(0, false, 0x0f55, 2, 1); // ~sign & xmm1
        self.sse(0, false, 0x0f56, 2, 3);
        self.sse(0, false, 0x0f28, 1, 2);
    }

    /// Converts 2 `f64` lanes in `XMM0` to 2 `f32` lanes in the low 64 bits of `XMM0` using
    /// round-to-odd on the low 29 bits, eliminating double rounding when followed by `VCVTPS2PH`.
    /// Clobbers `XMM1..3`, `RAX`. Preserves `RCX`, `RDX`.
    fn f64_rto_to_f32(&mut self) {
        self.number(RAX, 0x1fff_ffff);
        self.xmm_from(1, RAX);
        self.sse(0x66, false, 0x0f6c, 1, 1);
        self.sse(0, false, 0x0f28, 2, 0);
        self.sse(0x66, false, 0x0fdb, 2, 1); // low29
        self.sse(0x66, false, 0x0fdf, 1, 0); // xmm0 & !0x1fff_ffff
        self.zeros(3);
        self.code.extend([0x66, 0x0f, 0x38, 0x29, 0xd3]); // PCMPEQQ xmm2, xmm3 (low29 == 0)
        self.number(RAX, 1 << 29);
        self.xmm_from(3, RAX);
        self.sse(0x66, false, 0x0f6c, 3, 3);
        self.sse(0x66, false, 0x0fdf, 2, 3); // sticky bit (1 << 29 if low29 != 0)
        self.sse(0x66, false, 0x0feb, 1, 2); // (xmm0 & !0x1fff_ffff) | sticky
        self.sse(0x66, false, 0x0f5a, 0, 1); // CVTPD2PS xmm0, xmm1
    }

    /// Double-precision vector/scalar `FCVTZS`/`FCVTNS`/`FCVTPS`/`FCVTMS`/`FCVTAS` (`1D`/`2D`).
    fn fcvt_vector_double(&mut self, op: Op, word: u32) {
        let (n, unsigned, one) = (bits(word, 5, 5), bit(word, 29), bit(word, 28));
        let lanes = if one { 1 } else { 2 };
        let size = if one { 8 } else { 16 };
        self.get(0, n, 0, size);
        self.flush_denormals(0, true);
        if op == Op::Fcvtzs {
            self.sse(0, false, 0x0f28, 1, 0);
        } else if op == Op::Fcvtas {
            self.check_finite_vector(0, Double);
            self.round_away_vector(Double);
        } else {
            let mode = match op {
                Op::Fcvtns => 8,
                Op::Fcvtps => 10,
                _ => 9,
            };
            self.code.extend([0x66, 0x0f, 0x3a, 0x09, 0xc8, mode]); // ROUNDPD xmm1, xmm0, mode
        }
        // Check ALL lanes fit strictly within [0, 2^63) (unsigned) or (-2^63, 2^63) (signed)
        // before running CVTTSD2SI so no MXCSR flag is polluted on bailout.
        for lane in 0..lanes {
            if lane == 0 {
                self.sse(0x66, true, 0x0f7e, 1, RAX);
            } else {
                self.sse_3a(true, 0x16, 1, RAX, 1); // PEXTRQ RAX, xmm1, 1
            }
            if unsigned {
                self.number(RCX, 0x43e0_0000_0000_0000);
                self.rr(true, 0x3b, RAX, RCX);
                self.give_up(NOT_BELOW);
            } else {
                self.rr(true, 0x03, RAX, RAX); // 2 * |x|
                self.number(RCX, 0x43e0_0000_0000_0000_u64 << 1);
                self.rr(true, 0x3b, RAX, RCX);
                self.give_up(NOT_BELOW);
            }
        }
        // Convert lane 0 (rounded value -> integer, original -> PE flag).
        self.sse(0xf2, true, 0x0f2c, RAX, 1); // CVTTSD2SI RAX, xmm1
        self.sse(0xf2, true, 0x0f2c, RDX, 0); // CVTTSD2SI RDX, xmm0 (sets PE if fractional)
        if lanes == 2 {
            self.sse(0x66, false, 0x0f6d, 1, 1); // PUNPCKHQDQ xmm1, xmm1
            self.sse(0x66, false, 0x0f6d, 0, 0); // PUNPCKHQDQ xmm0, xmm0
            self.sse(0xf2, true, 0x0f2c, RCX, 1);
            self.sse(0xf2, true, 0x0f2c, RDX, 0);
            self.sse(0x66, true, 0x0f6e, 0, RAX);
            self.sse_3a(true, 0x22, 0, RCX, 1); // PINSRQ xmm0, RCX, 1
        } else {
            self.sse(0x66, true, 0x0f6e, 0, RAX);
        }
    }

    /// Vector/scalar `FCVTZS`/`FCVTZU` to fixed-point vector register (`Single` and `Double`).
    fn fcvt_fixed_vector(&mut self, word: u32) {
        let (d, n, number, unsigned) =
            (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 7), bit(word, 29));
        let (one, q) = (bit(word, 28), bit(word, 30));
        if number < 64 {
            // Single precision (1S / 2S / 4S).
            let fraction = 64 - number;
            let size = if one {
                4
            } else if q {
                16
            } else {
                8
            };
            self.get(0, n, 0, size);
            self.flush_denormals(0, false);
            let limit = u64::from(((127 + 31 - fraction as i32) as u32) << 23) - 1;
            if unsigned {
                // Canonicalize -0.0 -> +0.0 without touching non-zero negatives, then require u32 <= limit.
                self.with_table(1, 0xdb, 1, 0, WORD_NUMBERS); // |a|
                self.zeros(2);
                self.sse(0x66, false, 0x0f76, 1, 2); // xmm1 = (|a| == 0)
                self.sse(0x66, false, 0x0fdf, 1, 0); // xmm1 = (|a| == 0) ? 0 : a
            } else {
                self.with_table(1, 0xdb, 1, 0, WORD_NUMBERS); // |a|
            }
            self.four(2, limit);
            self.sse(0, false, 0x0f28, 3, 1);
            self.code.extend([0x66, 0x0f, 0x38, 0x3f, 0xda]); // PMAXUD xmm3, xmm2
            self.sse(0x66, false, 0x0f76, 2, 3); // PCMPEQD xmm2, xmm3
            self.sse(0, false, 0x0f50, RAX, 2);
            self.ri(false, 7, RAX, 15);
            self.give_up(NOT_EQUAL);
            self.four(1, u64::from((127 + fraction) << 23));
            self.sse(0, false, 0x0f59, 0, 1); // MULPS xmm0, 2^fraction
            self.sse(0xf3, false, 0x0f5b, 0, 0); // CVTTPS2DQ
            self.only(size, 0);
            self.set_number(d, 0, if one { 4 } else { 16 });
        } else {
            // Double precision (1D / 2D).
            let fraction = 128 - number;
            let lanes = if one { 1 } else { 2 };
            let size = if one { 8 } else { 16 };
            self.get(0, n, 0, size);
            self.flush_denormals(0, true);
            let limit = ((1023 + 63 - fraction as i32) as u64) << 52;
            for lane in 0..lanes {
                if lane == 0 {
                    self.sse(0x66, true, 0x0f7e, 0, RAX);
                } else {
                    self.sse_3a(true, 0x16, 0, RAX, 1);
                }
                if unsigned {
                    self.mov(true, RCX, RAX);
                    self.rr(true, 0x03, RCX, RCX);
                    self.code.extend([0x0f, 0x84, 0, 0, 0, 0]);
                    let is_zero = self.code.len();
                    self.number(RCX, limit);
                    self.rr(true, 0x3b, RAX, RCX);
                    self.give_up(ABOVE_OR_EQUAL);
                    self.arrive_local(is_zero);
                } else {
                    self.mov(true, RCX, RAX);
                    self.rr(true, 0x03, RCX, RCX);
                    self.number(RDX, limit << 1);
                    self.rr(true, 0x3b, RCX, RDX);
                    self.give_up(ABOVE_OR_EQUAL);
                }
            }
            self.number(RAX, ((1023 + fraction) as u64) << 52);
            self.xmm_from(1, RAX);
            self.sse(0x66, false, 0x0f6c, 1, 1);
            self.sse(0x66, false, 0x0f59, 0, 1); // MULPD xmm0, 2^fraction
            self.sse(0xf2, true, 0x0f2c, RAX, 0);
            if lanes == 2 {
                self.sse(0x66, false, 0x0f6d, 0, 0);
                self.sse(0xf2, true, 0x0f2c, RCX, 0);
                self.sse(0x66, true, 0x0f6e, 0, RAX);
                self.sse_3a(true, 0x22, 0, RCX, 1);
            } else {
                self.sse(0x66, true, 0x0f6e, 0, RAX);
            }
            self.set_number(d, 0, size);
        }
    }

    /// Vector half-precision `FSQRT` (`4H` and `8H`).
    fn half_sqrt_vector(&mut self, word: u32) {
        let (n, q) = (bits(word, 5, 5), bit(word, 30));
        self.hold_vector(n, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let halves = if q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            self.get(0, n, 8 * half, 8);
            self.cvt_ph2ps(0, 0);
            self.sse(0, false, 0x0f51, 0, 0); // SQRTPS
            self.check_half_4s();
            self.cvt_ps2ph(0, 0);
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0);
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            self.only(8, 0);
        }
    }

    /// Scalar half-precision `FMADD`, `FMSUB`, `FNMADD`, `FNMSUB` via exact `f64` FMA + RTO.
    fn half_madd_scalar(&mut self, word: u32) {
        let (n, m, a_reg) = (bits(word, 5, 5), bits(word, 16, 5), bits(word, 10, 5));
        self.hold_vector(n, true);
        self.hold_vector(m, true);
        self.hold_vector(a_reg, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        self.take_lane(RAX, a_reg, 0, 1);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
        self.cvt_ph2ps(0, 0);
        self.sse(0xf3, false, 0x0f5a, 0, 0); // CVTSS2SD
        self.take_lane(RAX, n, 0, 1);
        self.sse(0x66, false, 0x0f6e, 1, RAX);
        self.cvt_ph2ps(1, 1);
        self.sse(0xf3, false, 0x0f5a, 1, 1);
        self.take_lane(RAX, m, 0, 1);
        self.sse(0x66, false, 0x0f6e, 2, RAX);
        self.cvt_ph2ps(2, 2);
        self.sse(0xf3, false, 0x0f5a, 2, 2);
        let opcode = match (bit(word, 21), bit(word, 15)) {
            (false, false) => 0xb9,
            (false, true) => 0xbd,
            (true, false) => 0xbf,
            (true, true) => 0xbb,
        };
        self.fused(true, opcode, 0, 1, 2);
        self.f64_rto_to_f32();
        self.check_half_1s();
        self.cvt_ps2ph(0, 0);
        self.sse(0x66, false, 0x0f7e, 0, RAX);
        self.rr(false, 0x0fb7, RAX, RAX);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
    }

    /// Vector half-precision `FMLA` / `FMLS` (`4H` and `8H`) via exact `f64` FMA + RTO.
    fn half_fma_vector(&mut self, op: Op, word: u32) {
        let (d, n, m, q) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5), bit(word, 30));
        let subtract = op == Op::Fmls;
        self.hold_vector(d, true);
        self.hold_vector(n, true);
        self.hold_vector(m, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let halves = if q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            for pair in 0..2 {
                let at = 8 * half + 4 * pair;
                self.get(0, d, at, 4);
                self.cvt_ph2ps(0, 0);
                self.sse(0, false, 0x0f5a, 0, 0); // CVTPS2PD (low 2 lanes)
                self.get(1, n, at, 4);
                self.cvt_ph2ps(1, 1);
                self.sse(0, false, 0x0f5a, 1, 1);
                self.get(2, m, at, 4);
                self.cvt_ph2ps(2, 2);
                self.sse(0, false, 0x0f5a, 2, 2);
                self.fused(true, if subtract { 0xbc } else { 0xb8 }, 0, 1, 2);
                self.f64_rto_to_f32();
                if pair == 0 {
                    self.sse(0x66, true, 0x0f7e, 0, RCX);
                } else {
                    self.sse(0x66, true, 0x0f6e, 1, RCX);
                    self.sse(0x66, false, 0x0f6c, 1, 0);
                    self.sse(0, false, 0x0f28, 0, 1);
                }
            }
            self.check_half_4s();
            self.cvt_ps2ph(0, 0);
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0);
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            self.only(8, 0);
        }
    }

    /// Half-precision `FMLA` / `FMLS` by element (`H`, `4H`, `8H`) via exact `f64` FMA + RTO.
    fn half_fma_element(&mut self, word: u32) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let (reg_m, index) = (m & 15, bits(word, 11, 1) << 2 | bits(word, 21, 1) << 1 | m >> 4);
        let (one, q, subtract) = (bit(word, 28), bit(word, 30), bit(word, 14));
        self.hold_vector(d, true);
        self.hold_vector(n, true);
        self.hold_vector(reg_m, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        if one {
            self.take_lane(RAX, d, 0, 1);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            self.cvt_ph2ps(0, 0);
            self.sse(0xf3, false, 0x0f5a, 0, 0);
            self.take_lane(RAX, n, 0, 1);
            self.sse(0x66, false, 0x0f6e, 1, RAX);
            self.cvt_ph2ps(1, 1);
            self.sse(0xf3, false, 0x0f5a, 1, 1);
            self.take_lane(RAX, reg_m, 2 * index, 1);
            self.sse(0x66, false, 0x0f6e, 2, RAX);
            self.cvt_ph2ps(2, 2);
            self.sse(0xf3, false, 0x0f5a, 2, 2);
            self.fused(true, if subtract { 0xbd } else { 0xb9 }, 0, 1, 2);
            self.f64_rto_to_f32();
            self.check_half_1s();
            self.cvt_ps2ph(0, 0);
            self.sse(0x66, false, 0x0f7e, 0, RAX);
            self.rr(false, 0x0fb7, RAX, RAX);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            self.set_number(d, 0, 4);
            return;
        }
        let halves = if q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            for pair in 0..2 {
                let at = 8 * half + 4 * pair;
                self.get(0, d, at, 4);
                self.cvt_ph2ps(0, 0);
                self.sse(0, false, 0x0f5a, 0, 0);
                self.get(1, n, at, 4);
                self.cvt_ph2ps(1, 1);
                self.sse(0, false, 0x0f5a, 1, 1);
                self.take_lane(RAX, reg_m, 2 * index, 1);
                self.sse(0x66, false, 0x0f6e, 2, RAX);
                self.cvt_ph2ps(2, 2);
                self.sse(0xf3, false, 0x0f5a, 2, 2);
                self.sse(0x66, false, 0x0f6c, 2, 2); // broadcast f64 element to both lanes
                self.fused(true, if subtract { 0xbc } else { 0xb8 }, 0, 1, 2);
                self.f64_rto_to_f32();
                if pair == 0 {
                    self.sse(0x66, true, 0x0f7e, 0, RCX);
                } else {
                    self.sse(0x66, true, 0x0f6e, 1, RCX);
                    self.sse(0x66, false, 0x0f6c, 1, 0);
                    self.sse(0, false, 0x0f28, 0, 1);
                }
            }
            self.check_half_4s();
            self.cvt_ps2ph(0, 0);
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0);
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            self.only(8, 0);
        }
        self.set_number(d, 0, 16);
    }

    /// Half-precision vector/scalar comparisons (`FCMEQ`, `FCMGE`, `FCMGT`, `FACGE`, `FACGT`,
    /// and zero-compare variants) for `H`, `4H`, `8H`.
    fn half_compare_lanes(&mut self, op: Op, word: u32) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let (scalar, q) = (bit(word, 28), bit(word, 30));
        let zero = !matches!(op, Op::Fcmeq | Op::Fcmge | Op::Fcmgt | Op::Facge | Op::Facgt);
        self.hold_vector(n, true);
        if !zero {
            self.hold_vector(m, true);
        }
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let (kind, swapped) = match op {
            Op::Fcmeq | Op::FcmeqZero => (0, false),
            Op::Fcmgt | Op::Facgt | Op::FcmgtZero => (1, true),
            Op::Fcmge | Op::Facge | Op::FcmgeZero => (2, true),
            Op::FcmltZero => (1, false),
            _ => (2, false),
        };
        let halves = if !scalar && q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            if scalar {
                self.take_lane(RAX, n, 0, 1);
                self.sse(0x66, false, 0x0f6e, 0, RAX);
                self.cvt_ph2ps(0, 0);
                if zero {
                    self.zeros(1);
                } else {
                    self.take_lane(RAX, m, 0, 1);
                    self.sse(0x66, false, 0x0f6e, 1, RAX);
                    self.cvt_ph2ps(1, 1);
                }
            } else {
                self.get(0, n, 8 * half, 8);
                self.cvt_ph2ps(0, 0);
                if zero {
                    self.zeros(1);
                } else {
                    self.get(1, m, 8 * half, 8);
                    self.cvt_ph2ps(1, 1);
                }
            }
            if matches!(op, Op::Facge | Op::Facgt) {
                self.four(2, 0x7fff_ffff);
                self.sse(0, false, 0x0f54, 0, 2);
                self.sse(0, false, 0x0f54, 1, 2);
            }
            let (to, from) = if swapped { (1, 0) } else { (0, 1) };
            self.sse(0, false, 0x0fc2, to, from);
            self.byte(kind);
            if swapped {
                self.sse(0, false, 0x0f28, 0, 1);
            }
            self.sse(0x66, false, 0x0f6b, 0, 0); // PACKSSDW xmm0, xmm0 -> 4 x i16 masks
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if scalar {
            self.sse(0x66, false, 0x0f7e, 0, RAX);
            self.rr(false, 0x0fb7, RAX, RAX);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            self.set_number(d, 0, 4);
        } else {
            if low_saved {
                self.sse(0x66, true, 0x0f6e, 1, RDX);
                self.sse(0x66, false, 0x0f6c, 1, 0);
                self.sse(0, false, 0x0f28, 0, 1);
            } else {
                self.only(8, 0);
            }
            self.set_number(d, 0, 16);
        }
    }

    /// Vector half-precision pairwise ops (`FADDP`, `FMAXP`, `FMINP`, `FMAXNMP`, `FMINNMP`, `4H`/`8H`).
    fn half_pair_vector(&mut self, op: Op, word: u32) {
        let (n, m, q) = (bits(word, 5, 5), bits(word, 16, 5), bit(word, 30));
        self.hold_vector(n, true);
        self.hold_vector(m, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let halves = if q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            if !q {
                self.get(0, n, 0, 8);
                self.get(1, m, 0, 8);
            } else {
                let src = if half == 0 { n } else { m };
                self.get(0, src, 0, 8);
                self.get(1, src, 8, 8);
            }
            self.cvt_ph2ps(0, 0);
            self.cvt_ph2ps(1, 1);
            self.pairs(false);
            if op == Op::FaddPair {
                self.sse(0, false, 0x0f58, 0, 1);
                self.check_half_4s();
            } else {
                let max = matches!(op, Op::FmaxPair | Op::FmaxnmPair);
                self.sse(0, false, 0x0f28, 2, 0);
                self.sse(0, false, 0x0fc2, 2, 1);
                self.byte(3);
                self.sse(0, false, 0x0f50, RAX, 2);
                self.rr(false, 0x85, RAX, RAX);
                self.give_up(NOT_EQUAL);
                let opcode = if max { 0x0f5f } else { 0x0f5d };
                self.sse(0, false, 0x0f28, 2, 1);
                self.sse(0, false, opcode, 2, 0);
                self.sse(0, false, opcode, 0, 1);
                self.sse(0, false, if max { 0x0f54 } else { 0x0f56 }, 0, 2);
            }
            self.cvt_ps2ph(0, 0);
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0);
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            self.only(8, 0);
        }
    }

    /// Scalar half-precision `FMAXP`/`FMINP`/`FMAXNMP`/`FMINNMP` (pair of lanes 0 and 1 of `Vn`).
    fn half_extreme_pair_scalar(&mut self, word: u32) {
        let (n, max) = (bits(word, 5, 5), !bit(word, 23));
        self.hold_vector(n, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        self.take_lane(RAX, n, 0, 1);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
        self.cvt_ph2ps(0, 0);
        self.take_lane(RAX, n, 2, 1);
        self.sse(0x66, false, 0x0f6e, 1, RAX);
        self.cvt_ph2ps(1, 1);
        self.sse(0, false, 0x0f2e, 0, 1);
        self.give_up(PARITY);
        self.code.extend([0x75, 5]);
        self.sse(0, false, if max { 0x0f54 } else { 0x0f56 }, 0, 1);
        self.code.extend([0xeb, 4]);
        self.sse(0xf3, false, if max { 0x0f5f } else { 0x0f5d }, 0, 1);
        self.cvt_ps2ph(0, 0);
        self.sse(0x66, false, 0x0f7e, 0, RAX);
        self.rr(false, 0x0fb7, RAX, RAX);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
    }

    /// Half-precision `FMAXV`/`FMINV`/`FMAXNMV`/`FMINNMV` (`4H` and `8H`).
    fn half_extreme_across(&mut self, word: u32) {
        let (n, q, max) = (bits(word, 5, 5), bit(word, 30), !bit(word, 23));
        self.hold_vector(n, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let extreme_4s = |this: &mut Self| {
            let opcode = if max { 0x0f5f } else { 0x0f5d };
            this.sse(0, false, 0x0f28, 2, 1);
            this.sse(0, false, opcode, 2, 0);
            this.sse(0, false, opcode, 0, 1);
            this.sse(0, false, if max { 0x0f54 } else { 0x0f56 }, 0, 2);
        };
        self.get(0, n, 0, 8);
        self.cvt_ph2ps(0, 0);
        self.sse(0, false, 0x0f28, 2, 0);
        self.sse(0, false, 0x0fc2, 2, 0); // CMPUNORDPS (check NaN in low 4 halves)
        self.byte(3);
        self.sse(0, false, 0x0f50, RAX, 2);
        self.rr(false, 0x85, RAX, RAX);
        self.give_up(NOT_EQUAL);
        if q {
            self.get(1, n, 8, 8);
            self.cvt_ph2ps(1, 1);
            self.sse(0, false, 0x0f28, 2, 1);
            self.sse(0, false, 0x0fc2, 2, 1); // check NaN in high 4 halves
            self.byte(3);
            self.sse(0, false, 0x0f50, RAX, 2);
            self.rr(false, 0x85, RAX, RAX);
            self.give_up(NOT_EQUAL);
            extreme_4s(self);
        }
        // Reduce 4 f32 lanes in xmm0 down to lane 0.
        for order in [0x4e_u8, 0x01] {
            self.sse(0x66, false, 0x0f70, 1, 0);
            self.byte(order);
            extreme_4s(self);
        }
        self.cvt_ps2ph(0, 0);
        self.sse(0x66, false, 0x0f7e, 0, RAX);
        self.rr(false, 0x0fb7, RAX, RAX);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
    }

    /// Half-precision `SCVTF` / `UCVTF` (`H`, `4H`, `8H`). Every `i16`/`u16` is exact in `f32`,
    /// so `PMOVSXWD`/`PMOVZXWD` + `CVTDQ2PS` + `VCVTPS2PH` does a single exact rounding.
    fn half_cvtf(&mut self, word: u32) {
        let (n, unsigned, one, q) = (bits(word, 5, 5), bit(word, 29), bit(word, 28), bit(word, 30));
        self.hold_vector(n, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let widen = if unsigned { 0x33 } else { 0x23 }; // PMOVZXWD / PMOVSXWD
        if one {
            self.take_lane(RAX, n, 0, 1);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            self.code.extend([0x66, 0x0f, 0x38, widen, 0xc0]);
            self.sse(0, false, 0x0f5b, 0, 0); // CVTDQ2PS
            self.cvt_ps2ph(0, 0);
            self.sse(0x66, false, 0x0f7e, 0, RAX);
            self.rr(false, 0x0fb7, RAX, RAX);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
            return;
        }
        let halves = if q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            self.get(0, n, 8 * half, 8);
            self.code.extend([0x66, 0x0f, 0x38, widen, 0xc0]);
            self.sse(0, false, 0x0f5b, 0, 0); // CVTDQ2PS
            self.cvt_ps2ph(0, 0);
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0);
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            self.only(8, 0);
        }
    }

    /// Half-precision vector/scalar `FCVTZS`/`FCVTNS`/`FCVTPS`/`FCVTMS`/`FCVTAS` (`H`, `4H`, `8H`).
    fn fcvt_vector_half(&mut self, op: Op, word: u32) {
        let (n, unsigned, one, q) = (bits(word, 5, 5), bit(word, 29), bit(word, 28), bit(word, 30));
        self.hold_vector(n, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let halves = if !one && q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            if one {
                self.take_lane(RAX, n, 0, 1);
                self.sse(0x66, false, 0x0f6e, 0, RAX);
            } else {
                self.get(0, n, 8 * half, 8);
            }
            self.cvt_ph2ps(0, 0);
            if op == Op::Fcvtzs {
                self.sse(0, false, 0x0f28, 1, 0);
            } else if op == Op::Fcvtas {
                self.check_finite_vector(0, Single);
                self.round_away_vector(Single);
            } else {
                let mode = match op {
                    Op::Fcvtns => 8,
                    Op::Fcvtps => 10,
                    _ => 9,
                };
                self.code.extend([0x66, 0x0f, 0x3a, 0x08, 0xc8, mode]); // ROUNDPS xmm1, xmm0, mode
            }
            // Check every rounded lane fits in u16 [0, 65535] or i16 (-32768, 32767] BEFORE CVTTPS2DQ
            // so overflow/NaN/negative never pollutes MXCSR.
            if unsigned {
                self.four(2, 0x477f_ff00); // 65535.0_f32
                self.sse(0, false, 0x0f28, 3, 1);
            } else {
                self.four(2, 0x46ff_fe00); // 32767.0_f32
                self.with_table(1, 0xdb, 3, 1, WORD_NUMBERS); // |xmm1|
            }
            self.code.extend([0x66, 0x0f, 0x38, 0x3f, 0xda]); // PMAXUD xmm3, xmm2
            self.sse(0x66, false, 0x0f76, 2, 3); // PCMPEQD
            self.sse(0, false, 0x0f50, RAX, 2);
            self.ri(false, 7, RAX, 15);
            self.give_up(NOT_EQUAL);
            self.sse(0xf3, false, 0x0f5b, 3, 1); // CVTTPS2DQ xmm3, xmm1
            self.sse(0xf3, false, 0x0f5b, 2, 0); // CVTTPS2DQ xmm2, xmm0 (sets PE if fractional)
            if unsigned {
                self.code.extend([0x66, 0x0f, 0x38, 0x2b, 0xdb]); // PACKUSDW xmm3, xmm3
            } else {
                self.sse(0x66, false, 0x0f6b, 3, 3); // PACKSSDW xmm3, xmm3
            }
            self.sse(0, false, 0x0f28, 0, 3);
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if one {
            self.sse(0x66, false, 0x0f7e, 0, RAX);
            self.rr(false, 0x0fb7, RAX, RAX);
            self.sse(0x66, false, 0x0f6e, 0, RAX);
        } else if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0);
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            self.only(8, 0);
        }
    }

    /// Half-precision vector `FRINTN`/`P`/`M`/`Z`/`A`/`X`/`I` (`4H` and `8H`).
    fn half_frint_vector(&mut self, op: Op, word: u32) {
        let (n, q) = (bits(word, 5, 5), bit(word, 30));
        self.hold_vector(n, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        let halves = if q { 2 } else { 1 };
        let mut low_saved = false;
        for half in 0..halves {
            self.get(0, n, 8 * half, 8);
            self.cvt_ph2ps(0, 0);
            if op == Op::Frinta {
                self.check_finite_vector(0, Single);
                self.round_away_vector(Single);
                self.sse(0, false, 0x0f28, 0, 1);
            } else {
                let mode = match op {
                    Op::Frintn => 8,
                    Op::Frintp => 10,
                    Op::Frintm => 9,
                    Op::Frintz => 11,
                    Op::Frintx => 4,
                    _ => 12,
                };
                self.code.extend([0x66, 0x0f, 0x3a, 0x08, 0xc0, mode]); // ROUNDPS xmm0, xmm0, mode
                self.check_half_4s();
            }
            self.cvt_ps2ph(0, 0);
            if halves == 2 && half == 0 {
                self.sse(0x66, true, 0x0f7e, 0, RDX);
                low_saved = true;
            }
        }
        if low_saved {
            self.sse(0x66, true, 0x0f6e, 1, RDX);
            self.sse(0x66, false, 0x0f6c, 1, 0);
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            self.only(8, 0);
        }
    }

    /// Half-precision scalar `FRINTN`/`P`/`M`/`Z`/`A`/`X`/`I` (`H`).
    fn half_frint_scalar(&mut self, word: u32) {
        let n = bits(word, 5, 5);
        self.hold_vector(n, true);
        self.give_up_on_fpcr((1 << 19) | (1 << 26)); // FZ16 | AHP
        self.take_lane(RAX, n, 0, 1);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
        self.cvt_ph2ps(0, 0);
        let kind = bits(word, 15, 3);
        if kind == 4 {
            self.check_finite_vector(0, Single);
            self.round_away_vector(Single);
            self.sse(0, false, 0x0f28, 0, 1);
        } else {
            let mode = [8, 10, 9, 11, 0, 0, 4, 12][kind as usize];
            self.round(Single, 0, 0, mode);
            self.check_half_1s();
        }
        self.cvt_ps2ph(0, 0);
        self.sse(0x66, false, 0x0f7e, 0, RAX);
        self.rr(false, 0x0fb7, RAX, RAX);
        self.sse(0x66, false, 0x0f6e, 0, RAX);
    }
}
