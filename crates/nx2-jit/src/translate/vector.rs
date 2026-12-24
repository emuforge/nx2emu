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
const NEGATIVE: u8 = 8;
const PARITY: u8 = 10;

/// Which vector instructions are translated.
pub fn can(op: Op, word: u32) -> bool {
    use Op::{
        CvtfInt, FabsScalar, FaddScalar, Fcmp, Fcsel, Fcvt, FcvtInt, FdivScalar, FmaddScalar,
        FmaxScalar, FmaxnmScalar, FminScalar, FminnmScalar, FmovGen, FmovImm, FmovReg, FmulScalar,
        FnegScalar, FnmulScalar, FrintScalar, FsqrtScalar, FsubScalar,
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
        FmovReg | FabsScalar | FnegScalar | FaddScalar | FsubScalar | FmulScalar | FnmulScalar
        | FdivScalar | FsqrtScalar | FmaddScalar | Fcmp | Fcsel | FmovImm => !half,
        FmovGen => bits(word, 22, 2) != 3,
        Fcvt => !half && bits(word, 15, 2) < 2,
        CvtfInt => !half,
        // Not away from zero for the half, which the host does not have.
        FcvtInt => !half && bits(word, 16, 3) < 2,
        FrintScalar => !half,
        // Of one number, or of signed ones.
        Op::Cvtf => !bit(word, 20) && (bit(word, 28) || !bit(word, 29)),
        Op::Fadd | Op::Fsub | Op::Fmul | Op::Fmla | Op::Fmls => bit(word, 21),
        Op::FmulElement | Op::FmlaFmlsElement => bit(word, 23),
        FmaxScalar | FminScalar | FmaxnmScalar | FminnmScalar | Op::Fccmp => !half,
        Op::Fmax | Op::Fmin | Op::Fmaxnm | Op::Fminnm | Op::Fdiv => bit(word, 21),
        Op::Fcmeq | Op::Fcmge | Op::Fcmgt | Op::Facge | Op::Facgt => bit(word, 21),
        Op::Fabs
        | Op::Fneg
        | Op::Fsqrt
        | Op::FcmgtZero
        | Op::FcmgeZero
        | Op::FcmeqZero
        | Op::FcmleZero
        | Op::FcmltZero => !bit(word, 20),
        // To numbers with 32 bits.
        Op::Fcvtzs => !bit(word, 20) && !bit(word, 22),
        Op::FaddpScalar | Op::FmaxpScalar | Op::FmaxnmpScalar => bit(word, 29),
        Op::FmaxAcross | Op::FmaxnmAcross => bit(word, 29),
        Op::FaddPair | Op::FmaxPair | Op::FminPair | Op::FmaxnmPair | Op::FminnmPair | Op::Fabd => {
            bit(word, 21)
        }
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
            assert!(!self.fixed_vectors, "a loop holds all that it uses");
            let free = VECTORS.into_iter().filter(|&reg| self.pinned_vectors >> reg & 1 == 0);
            let oldest = |&reg: &Reg| self.held.vectors[reg as usize].map_or(0, |held| held.used);
            let reg = free.min_by_key(oldest).expect("no instruction needs this many");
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
    fn transfer_vector(&mut self, register: u32, size: u32, load: bool, address: Address) {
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
    fn arithmetic(&mut self, op: Op, word: u32) {
        self.clobber();
        self.in_arithmetic = true;
        self.can_be_given_up();
        if self.small
            && let Some(operands) = operands(op, word)
        {
            // All are held before the first check.
            let held: Vec<Reg> = operands.iter().map(|&n| self.hold_vector(n, true)).collect();
            self.zeros(1);
            held.into_iter().for_each(|from| self.find_small(from, bit(word, 22)));
            self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xc9]); // PTEST
            self.give_up(NOT_EQUAL);
            self.found_small = self.given_up.pop();
        }
    }

    /// Adds to XMM1 what is small in a register, or the smallest normal number. XMM2 gets the numbers without their signs, and
    /// XMM3 changes.
    fn find_small(&mut self, from: Reg, double: bool) {
        let first = WORD_NUMBERS + if double { 6 } else { 0 };
        let (map, greater) = if double { (2, 0x37) } else { (1, 0x66) };
        self.with_table(1, 0xdb, 2, from, first); // VPAND
        self.with_table(map, greater, 3, 2, first + 4);
        self.sse(0x66, false, 0x0fdf, 3, 2); // PANDN: what is not zero, and not above the smallest normal number
        self.sse(0x66, false, 0x0feb, 1, 3);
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

    /// Stops at a small number in XMM0 when FPCR wants it to be zero. Most arithmetic does that by itself. Changes XMM1.
    fn stop_at_small(&mut self, vector: bool, f: Format) {
        self.sse(0, false, 0x0f57, 1, 1);
        self.sse(if vector { f.vector() } else { f.scalar() }, false, 0x0f58, 1, 0); // ADDPS or ADDSS
    }

    /// The interpreter does this instruction when the host's condition holds.
    fn give_up(&mut self, condition: u8) {
        self.code.extend([0x0f, 0x80 | condition, 0, 0, 0, 0]);
        self.given_up.push(self.here());
    }

    /// Goes to the interpreter when the number in XMM0 is NaN, infinite or the smallest normal one. The host says nothing of a
    /// small operand next to an infinite one, whose product is NaN when FPCR wants the small one to be zero. Changes RAX and
    /// RCX.
    fn check_number(&mut self, f: Format) {
        let double = f == Double;
        self.sse(0x66, double, 0x0f7e, 0, RAX);
        self.rr(double, 0x03, RAX, RAX); // The sign goes.
        if double {
            self.rm(0, true, 0x3b, RAX, Self::table(WORD_NUMBERS + 13), false);
            self.give_up(EQUAL);
            self.rm(0, true, 0x3b, RAX, Self::table(WORD_NUMBERS + 12), false);
        } else {
            self.ri(false, 7, RAX, 0x0100_0000);
            self.give_up(EQUAL);
            self.ri(false, 7, RAX, 0xff00_0000_u32 as i32);
        }
        self.give_up(ABOVE_OR_EQUAL);
        self.checked_result = self.here();
    }

    /// The same for each number in XMM0. Changes XMM2 and XMM3.
    fn check_vector(&mut self, f: Format) {
        let double = f == Double;
        let first = WORD_NUMBERS + if double { 6 } else { 0 };
        self.with_table(1, 0xdb, 2, 0, first); // VPAND
        // VPCMPGTQ or VPCMPGTD, and VPCMPEQQ or VPCMPEQD
        let (map, greater, equal) = if double { (2, 0x37, 0x29) } else { (1, 0x66, 0x76) };
        self.with_table(map, greater, 3, 2, first + 2);
        self.with_table(map, equal, 2, 2, first + 4);
        self.sse(0x66, false, 0x0feb, 2, 3); // POR
        self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xd2]); // PTEST
        self.give_up(NOT_EQUAL);
        self.checked_result = self.here();
    }

    /// The result in XMM0 did not pass its check. When no operand is infinite or NaN, an infinite one is right, and so are the
    /// host's flags: the arithmetic has overflowed, or divided by zero. Then it goes on at `back`. A small number divided by
    /// zero is NaN when FPCR wants the small one to be zero, and the host only tells of the division. Changes XMM1 to XMM3.
    fn allow_infinite(&mut self, op: Op, word: u32, back: i64) {
        let double = bit(word, 22);
        let first = WORD_NUMBERS + if double { 6 } else { 0 };
        let (map, greater, equal) = if double { (2, 0x37, 0x29) } else { (1, 0x66, 0x76) };
        // Whether the result is NaN, or the smallest normal number.
        self.sse(0, false, 0x0f28, 1, 0);
        self.sse(if double { 0x66 } else { 0 }, false, 0x0fc2, 1, 1); // CMPPS for unordered ones
        self.byte(3);
        self.with_table(1, 0xdb, 2, 0, first); // VPAND
        self.with_table(map, equal, 2, 2, first + 4);
        self.sse(0x66, false, 0x0feb, 1, 2); // POR
        for guest in operands(op, word).expect("it is in the list") {
            let held = VECTORS
                .into_iter()
                .find(|&r| self.held.vectors[r as usize].is_some_and(|held| held.guest == guest));
            let from = held.unwrap_or_else(|| {
                self.load_vector(2, 16, Self::v(guest));
                2
            });
            self.with_table(1, 0xdb, 2, from, first);
            self.with_table(map, greater, 3, 2, first + 2);
            self.sse(0x66, false, 0x0feb, 1, 3);
            if matches!(op, Op::Fdiv | Op::FdivScalar) {
                self.find_small(from, double);
            }
        }
        self.code.extend([0x66, 0x0f, 0x38, 0x17, 0xc9]); // PTEST
        self.code.extend([0x75, 5, 0xe9]); // JNE, and JMP
        self.distance(back);
    }

    /// An AVX instruction for 128 bits, with two words of the core's table.
    fn with_table(&mut self, map: u8, opcode: u8, to: Reg, from: Reg, word: usize) {
        self.code.extend([0xc4, 0xc0 | map, (!from & 15) << 3 | 1, opcode, 0x47 | to << 3]);
        let offset = Self::table(word).offset;
        self.byte(i8::try_from(offset).expect("the numbers are near") as u8);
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
    fn read(&mut self, scratch: Reg, n: u32, size: u32, alone: bool) -> Reg {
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
            let infinite = matches!(
                op,
                Op::FaddScalar
                    | Op::FsubScalar
                    | Op::FmulScalar
                    | Op::FnmulScalar
                    | Op::FdivScalar
                    | Op::FmaddScalar
                    | Op::Fadd
                    | Op::Fsub
                    | Op::Fmul
                    | Op::FmulElement
                    | Op::Fdiv
                    | Op::Fmla
                    | Op::Fmls
                    | Op::FmlaFmlsElement
            );
            let infinite = infinite.then_some(self.checked_result);
            let (before, after) = (self.before, self.held);
            self.cold.push(Cold { small, infinite, from, back, before, after, op, word });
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
            let operands = [0, 5, 10, 16].map(|field| bits(word, field, 5));
            let (before, after) = (cold.before, cold.after);
            self.held = before;
            if let Some(back) = cold.infinite {
                self.allow_infinite(cold.op, word, back);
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
                self.number_of(0, n, f);
                self.set_number(d, 0, f.size());
            }
            Op::FabsScalar | Op::FnegScalar => {
                self.clobber();
                let double = f == Double;
                self.take_lane(RAX, n, 0, if double { 3 } else { 2 });
                // BTR or BTC of the sign.
                self.opcode(0, double, 0x0fba, 0, 0, RAX, false);
                self.byte(if op == Op::FabsScalar { 0xf0 } else { 0xf8 } | RAX);
                self.byte(if double { 63 } else { 31 });
                self.sse(0x66, double, 0x0f6e, 0, RAX);
                self.set_number(d, 0, f.size());
            }
            Op::FmovImm => {
                self.number(RAX, constant(f == Double, bits(word, 13, 8)));
                self.sse(0x66, true, 0x0f6e, 0, RAX);
                self.set_number(d, 0, f.size());
            }
            Op::FmovGen => {
                let (upper, wide) = (bits(word, 22, 2) == 2, bit(word, 31));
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
                    self.sse(0x66, wide, 0x0f6e, 0, from);
                    self.set_number(d, 0, if wide { 8 } else { 4 });
                }
            }
            Op::ModifiedImm => {
                let mode = bits(word, 12, 4);
                self.number(RAX, modified_immediate(word));
                self.sse(0x66, true, 0x0f6e, 0, RAX);
                if q {
                    self.sse(0x66, false, 0x0f6c, 0, 0); // PUNPCKLQDQ
                }
                if mode < 12 && mode & 1 == 1 {
                    // ORR and BIC
                    self.get(1, d, 0, if q { 16 } else { 8 });
                    self.sse(0x66, false, if bit(word, 29) { 0x0fdb } else { 0x0feb }, 0, 1);
                }
                self.set_v(d, 0);
            }
            Op::InsGeneral | Op::InsElement | Op::Umov | Op::DupScalar => self.element(op, word),
            Op::Fcsel => {
                // Both before the jump, as what is held has to be the same on both ways.
                self.hold_vector(n, true);
                self.hold_vector(m, true);
                let holds = self.condition(bits(word, 12, 4));
                self.number_of(0, m, f);
                let start = self.code.len() + 2;
                if holds != CC_ALWAYS {
                    self.code.extend([0x70 | holds ^ 1, 0]);
                }
                self.number_of(0, n, f);
                if holds != CC_ALWAYS {
                    self.code[start - 1] = (self.code.len() - start) as u8;
                }
                self.set_number(d, 0, f.size());
            }
            Op::Fcmp => {
                self.arithmetic(op, word);
                self.compare(word, f);
                self.flags = Flags::Memory;
            }
            Op::Fccmp => {
                self.arithmetic(op, word);
                self.hold_vector(n, true);
                self.hold_vector(m, true);
                let holds = self.condition(bits(word, 12, 4));
                let start = self.code.len() + 2;
                if holds != CC_ALWAYS {
                    self.code.extend([0x70 | holds ^ 1, 0]);
                }
                self.compare(word & !8, f);
                if holds != CC_ALWAYS {
                    self.code.extend([0xeb, 0]);
                    let end = self.code.len();
                    self.code[start - 1] = (end - start) as u8;
                    self.number(RAX, Self::flag_bits(bits(word, 0, 4)));
                    self.store_flags(RAX);
                    self.code[end - 1] = (self.code.len() - end) as u8;
                }
                self.flags = Flags::Memory;
            }
            Op::Fabs | Op::Fneg => {
                let size = if q { 16 } else { 8 };
                let one = if f == Double { 1 << 63 } else { 0x8000_0000_8000_0000 };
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
                let base = self.base(n);
                let offset = if mode == 1 { 0 } else { change };
                let [low, high] = [0, size as i32].map(|more| Self::guest(base, offset + more));
                self.place();
                if load {
                    // Both, before a register changes.
                    self.load_vector(0, size, low);
                    self.load_vector(1, size, high);
                    self.set_v(register, 0);
                    self.set_v(second, 1);
                } else {
                    self.transfer_vector(register, size, false, low);
                    self.transfer_vector(second, size, false, high);
                }
                if mode & 1 == 1 {
                    self.move_base(n, base, change);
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
                self.check(RDX);
                self.transfer_vector(register, size, load, Self::guest(RDX, 0));
            }
            Op::LdStSimdUnsigned => {
                let base = self.base(n);
                let offset = (bits(word, 10, 12) << scale) as i32;
                self.transfer_vector(register, size, load, Self::guest(base, offset));
            }
            _ => {
                let base = self.base(n);
                let indexed = op == Op::LdStSimdIndexed;
                let offset = if !indexed || bit(word, 11) { imm9 } else { 0 };
                self.transfer_vector(register, size, load, Self::guest(base, offset));
                if indexed {
                    self.move_base(n, base, imm9);
                }
            }
        }
    }

    /// Arithmetic.
    fn numbers(&mut self, op: Op, word: u32, f: Format) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let (scalar, vector, wide) = (f.scalar(), f.vector(), f == Double);
        // First, so that `arithmetic` notes what is held.
        let general = (op == Op::CvtfInt && n != 31).then(|| self.x(n, RAX));
        self.arithmetic(op, word);
        match op {
            Op::FaddScalar | Op::FsubScalar | Op::FmulScalar | Op::FnmulScalar | Op::FdivScalar => {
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
            }
            Op::FaddpScalar => {
                let size = if wide { 8 } else { 4 };
                self.number_of(0, n, f);
                self.get(1, n, size, size);
                self.sse(scalar, false, 0x0f58, 0, 1);
                self.check_number(f);
            }
            Op::Fcvtzs => {
                let size = match (bit(word, 28), bit(word, 30)) {
                    (true, _) => 4,
                    (_, true) => 16,
                    _ => 8,
                };
                self.get(0, n, 0, size);
                if bit(word, 29) {
                    // From 0 to the last number below 2^31. The host's flags would be wrong for others.
                    self.four(1, 0x4eff_ffff);
                    self.sse(0, false, 0x0f28, 2, 0);
                    self.code.extend([0x66, 0x0f, 0x38, 0x3f, 0xd1]); // PMAXUD
                    self.sse(0x66, false, 0x0f76, 1, 2); // PCMPEQD
                    self.sse(0, false, 0x0f50, RAX, 1);
                    self.ri(false, 7, RAX, 15);
                    self.give_up(NOT_EQUAL);
                    self.stop_at_small(true, f);
                    self.sse(0xf3, false, 0x0f5b, 0, 0); // CVTTPS2DQ
                } else {
                    self.stop_at_small(true, f);
                    self.sse(0xf3, false, 0x0f5b, 0, 0);
                    // What the host gives for all that does not fit.
                    self.four(1, 0x8000_0000);
                    self.sse(0x66, false, 0x0f76, 1, 0);
                    self.sse(0, false, 0x0f50, RAX, 1);
                    self.rr(false, 0x85, RAX, RAX);
                    self.give_up(NOT_EQUAL);
                }
            }
            Op::FsqrtScalar => {
                self.number_of(0, n, f);
                self.sse(scalar, false, 0x0f51, 0, 0);
                self.check_number(f);
            }
            Op::FmaddScalar => {
                self.number_of(0, bits(word, 10, 5), f);
                let a = self.read(1, n, f.size(), false);
                let b = self.read(2, m, f.size(), false);
                let opcode = match (bit(word, 21), bit(word, 15)) {
                    (false, false) => 0xb9,
                    (false, true) => 0xbd,
                    (true, false) => 0xbf,
                    (true, true) => 0xbb,
                };
                self.fused(wide, opcode, 0, a, b);
                self.check_number(f);
            }
            Op::Fcvt => {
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
                self.stop_at_small(false, f);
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
                self.number_of(0, n, f);
                // Even, up, down, zero, and twice the mode of FPCR. Only FRINTX says that it was not exact.
                let mode = [8, 10, 9, 11, 0, 0, 4, 12][bits(word, 15, 3) as usize];
                self.stop_at_small(false, f);
                if bits(word, 15, 3) == 4 {
                    // Away from zero for the half: twice what is behind the point says whether it is one more. All of this is
                    // exact, but for the sign of zero, which is that of the operand.
                    self.check_number(f);
                    let sign = if wide { 1 << 63 } else { 0x8000_0000 };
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
            Op::Cvtf if bit(word, 28) || f == Double => {
                let unsigned = bit(word, 29);
                self.sse(0, false, 0x0f57, 0, 0);
                self.take_lane(RAX, n, 0, if wide { 3 } else { 2 });
                if !wide && !unsigned {
                    self.rr(true, 0x63, RAX, RAX); // MOVSXD
                }
                if wide && unsigned {
                    self.rr(true, 0x85, RAX, RAX);
                    self.give_up(NEGATIVE);
                }
                self.sse(scalar, true, 0x0f2a, 0, RAX);
                if !bit(word, 28) {
                    self.sse(0, false, 0x0f57, 1, 1);
                    self.take_lane(RAX, n, 8, 3);
                    self.sse(0xf2, true, 0x0f2a, 1, RAX);
                    self.sse(0x66, false, 0x0f6c, 0, 1); // PUNPCKLQDQ
                }
            }
            Op::Cvtf => {
                let one = bit(word, 28);
                let size = if one { 4 } else { 8 << bits(word, 30, 1) };
                self.get(0, n, 0, size);
                self.sse(0, false, 0x0f5b, 0, 0); // CVTDQ2PS
            }
            Op::Fcmeq | Op::Fcmge | Op::Fcmgt | Op::Facge | Op::Facgt => {
                self.compare_lanes(op, word, f);
            }
            Op::FcmgtZero | Op::FcmgeZero | Op::FcmeqZero | Op::FcmleZero | Op::FcmltZero => {
                self.compare_lanes(op, word, f);
            }
            Op::FmaxAcross | Op::FmaxnmAcross => {
                self.get(0, n, 0, 16);
                for _ in 0..2 {
                    self.sse(0, false, 0x0f28, 1, 0);
                    self.pairs(false);
                    self.extreme_numbers(!bit(word, 23), vector);
                }
                self.only(4, 0);
            }
            _ => self.vectors(op, word, f, vector),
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
        self.stop_at_small(false, f);
        self.round(f, 1, 0, [8, 10, 9, 11][bits(word, 19, 2) as usize]);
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

    /// FADD, FSUB, FMUL, FMLA and FMLS, also with one element for all lanes.
    fn vectors(&mut self, op: Op, word: u32, f: Format, vector: u8) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let wide = f == Double;
        let element = matches!(op, Op::FmulElement | Op::FmlaFmlsElement);
        let one = (element || op == Op::Fabd) && bit(word, 28);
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
        // These need both in registers that they can change.
        let copies = pairs
            || matches!(op, Op::Fdiv | Op::Fsqrt | Op::Fmax | Op::Fmaxnm | Op::Fmin | Op::Fminnm);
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
        } else {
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
                return;
            }
            Op::Fadd => self.three(vector, 0x58, 0, a, b),
            Op::Fsub | Op::Fabd => self.three(vector, 0x5c, 0, a, b),
            _ => self.three(vector, 0x59, 0, a, b),
        }
        self.check_vector(f);
        if op == Op::Fabd {
            self.with_table(1, 0xdb, 0, 0, WORD_NUMBERS + if wide { 6 } else { 0 }); // VPAND
        }
        // Zero less zero is negative when numbers are rounded down.
        self.only(size, 0);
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

    /// The larger ones of XMM0 and XMM1, or the smaller ones, but not of NaN. Changes RAX and XMM2.
    fn extreme_numbers(&mut self, max: bool, vector: u8) {
        self.sse(0, false, 0x0f28, 2, 0);
        self.sse(vector, false, 0x0fc2, 2, 1); // CMPUNORDPS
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
    }
}
