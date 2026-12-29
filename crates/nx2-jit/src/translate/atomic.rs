//! Accesses for which others must not write in between.
//!
//! They keep to what [`nx2_mem::Version`] says, and so does the interpreter. When another thread has the version, and for
//! what is rare, the interpreter's function does the whole instruction.

use std::mem::offset_of;

use nx2_cpu::{Exclusive, Op, ThreadContext};

use super::vector::NOT_EQUAL;
use super::{
    ATOMIC, Address, Block, EXIT_ATOMIC, Flags, POOL, RAX, RCX, RDX, Reg, Registers, WORD_SCRATCH,
    WORD_VERSIONS, bits,
};

/// Above (unsigned >).
const ABOVE: u8 = 0x7;
const LOCK: u8 = 0xf0;

/// An access that the interpreter's function does after all: the jumps that lead here, where it goes on, and what is held.
pub struct Slow {
    from: Vec<i64>,
    back: i64,
    before: Registers,
    after: Registers,
    pc: u64,
    now: usize,
    op: Op,
    word: u32,
}

/// The registers that get a value, one bit each.
fn changes(op: Op, word: u32) -> u64 {
    let all = match op {
        Op::Stxr | Op::Stxp | Op::Cas => 1 << bits(word, 16, 5),
        Op::Casp => 3 << bits(word, 16, 5),
        Op::Ldxp => 1 << bits(word, 0, 5) | 1 << bits(word, 10, 5),
        _ => 1 << bits(word, 0, 5),
    };
    all & 0x7fff_ffff_u64
}

impl Block {
    pub(super) fn atomic(&mut self, op: Op, word: u32) {
        let (t, n, s) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let here = match op {
            Op::Cas | Op::Ldxr => true,
            // Others are left open by Arm.
            Op::Stxr => s != t && (s != n || n == 31),
            // ADD, CLR, EOR, SET, SMAX, SMIN, UMAX, UMIN and SWP
            Op::AtomicOp => matches!(bits(word, 12, 4), 0..=8),
            _ => false,
        };
        if !here {
            let changed = changes(op, word);
            self.save_flags();
            self.call_atomic(op, word, self.pc, self.now);
            self.written();
            self.load_changed(changed);
            self.checked &= !changed;
            (0..31).filter(|n| changed >> n & 1 == 1).for_each(|n| self.known[n] = None);
            return;
        }
        let scale = bits(word, 30, 2);
        self.clobber();
        let base = self.base(n);
        // All that is used has its register before the first jump, and results have their old value until the end.
        let mut hold = |n: u32| (n != 31).then(|| self.hold(n, true, false));
        let (t_reg, s_reg) = (hold(t), if op == Op::Ldxr { None } else { hold(s) });
        let before = self.held;
        let mut from = Vec::new();
        if matches!(op, Op::Ldxr | Op::Stxr) && scale != 0 {
            self.opcode(0, false, 0xf6, 0, 0, base, base >= 4); // TEST base_lo, (1 << scale) - 1
            self.byte(0xc0 | base & 7);
            self.byte((1 << scale) - 1);
            self.leave_when(NOT_EQUAL, &mut from);
        }
        // ARMv8.4-A FEAT_LSE2: intra-granule unaligned LSE atomics stay in one 16-byte granule and
        // one 4 KiB page; only cross-granule accesses need the slow path.
        if matches!(op, Op::Cas | Op::AtomicOp) && scale != 0 {
            self.mov(false, RAX, base);
            self.ri(false, 4, RAX, 15);
            self.ri(false, 7, RAX, 16 - (1 << scale));
            self.leave_when(ABOVE, &mut from);
        }
        let memory = self.resolve_guest_into(base, 0, 1 << scale, op != Op::Ldxr, Some(&mut from));
        // Stash the resolved 40-bit guest physical offset while `version` / `take_version` uses RCX.
        self.rm(0, true, 0x89, RCX, Self::table(WORD_SCRATCH), false);
        let (result, value) = match op {
            Op::Cas => {
                self.take_version(base, &mut from);
                self.rm(0, true, 0x8b, RAX, Self::table(WORD_SCRATCH), false);
                self.rm(0, true, 0x89, RCX, Self::table(WORD_SCRATCH), false);
                self.mov(true, RCX, RAX);
                self.low(RAX, s_reg, scale);
                let new = self.or_zero(t_reg);
                self.exchanges(scale, 0x0fb0, new, memory);
                self.rm(0, true, 0x8b, RCX, Self::table(WORD_SCRATCH), false);
                (s, RAX)
            }
            Op::AtomicOp => {
                self.take_version(base, &mut from);
                self.rm(0, true, 0x8b, RAX, Self::table(WORD_SCRATCH), false);
                self.rm(0, true, 0x89, RCX, Self::table(WORD_SCRATCH), false);
                self.mov(true, RCX, RAX);
                self.exchange(bits(word, 12, 4), scale, t_reg.is_some(), s_reg, memory);
                self.rm(0, true, 0x8b, RCX, Self::table(WORD_SCRATCH), false);
                (t, RAX)
            }
            Op::Ldxr => {
                self.version(base);
                self.rm(0, true, 0x8b, RDX, VERSION, false);
                self.code.extend([0xf6, 0xc2, 1]); // TEST DL, 1
                self.leave_when(NOT_EQUAL, &mut from);
                self.rm(0, true, 0x8b, RCX, Self::table(WORD_SCRATCH), false);
                self.place();
                self.load(RAX, scale, memory);
                self.rm(0, true, 0x89, base, marked(offset_of!(Exclusive, address)), false);
                self.rm(0, true, 0x89, RDX, marked(offset_of!(Exclusive, mark)), false);
                self.rm(0, true, 0x89, RAX, marked(offset_of!(Exclusive, value)), false);
                self.rm(0, true, 0xc7, 0, marked(offset_of!(Exclusive, value) + 8), false);
                self.code.extend([0; 4]);
                self.size(1 << scale);
                (t, RAX)
            }
            _ => {
                self.rm(0, true, 0x3b, base, marked(offset_of!(Exclusive, address)), false);
                self.leave_when(NOT_EQUAL, &mut from);
                self.rm(0, false, 0x80, 7, marked(offset_of!(Exclusive, size)), false); // CMP
                self.byte(1 << scale);
                self.leave_when(NOT_EQUAL, &mut from);
                self.version(base);
                self.rm(0, true, 0x8b, RAX, marked(offset_of!(Exclusive, mark)), false);
                self.lea(true, RDX, Address { base: RAX, index: None, offset: 1 });
                self.byte(LOCK);
                self.rm(0, true, 0x0fb1, RDX, VERSION, false); // CMPXCHG
                self.leave_when(NOT_EQUAL, &mut from);
                self.rm(0, true, 0x8b, RAX, Self::table(WORD_SCRATCH), false);
                self.rm(0, true, 0x89, RCX, Self::table(WORD_SCRATCH), false);
                self.mov(true, RCX, RAX);
                self.rm(0, true, 0x8b, RAX, marked(offset_of!(Exclusive, value)), false);
                let new = self.or_zero(t_reg);
                self.exchanges(scale, 0x0fb0, new, memory);
                self.code.extend([0x0f, 0x95, 0xc0]); // SETNE AL, which changes no flags
                self.size(0);
                self.rm(0, true, 0x8b, RCX, Self::table(WORD_SCRATCH), false);
                (s, RAX)
            }
        };
        match op {
            Op::Ldxr => {}
            Op::AtomicOp => {
                self.rm(0, true, 0x83, 0, VERSION, false); // ADD
                self.byte(1);
            }
            _ => {
                // When nothing was written, the version is what it was. Otherwise cores that try in vain could keep an
                // exclusive store of another one from ever working. The host's zero flag says that it was written.
                self.code.extend([0x0f, 0x94, 0xc2, 0x0f, 0xb6, 0xd2]); // SETE DL, and MOVZX EDX, DL
                let change = Address { base: RDX, index: Some((RDX, 0)), offset: -1 };
                self.lea(true, RDX, change);
                self.rm(0, true, 0x01, RDX, VERSION, false); // ADD
            }
        }
        self.flags = Flags::Memory;
        if result != 31 {
            let to = self.result(result);
            self.low(to, Some(value), if op == Op::Stxr { 0 } else { scale });
        }
        let (back, after) = (self.here(), self.held);
        self.slow.push(Slow { from, back, before, after, pc: self.pc, now: self.now, op, word });
    }

    /// RCX is the address of the version for the address in `base`.
    fn version(&mut self, base: Reg) {
        self.mov(false, RCX, base);
        self.ri(false, 4, RCX, 0xff0);
        self.shift(false, 4, RCX, 2);
        self.rm(0, true, 0x03, RCX, Self::table(WORD_VERSIONS), false);
    }

    /// Lets nobody else exchange anything there, with a brief spin before falling back to the slow path.
    fn take_version(&mut self, base: Reg, from: &mut Vec<i64>) {
        self.version(base);
        self.number(RDX, 64);
        let retry = self.code.len();
        self.byte(LOCK);
        self.rm(0, true, 0x0fba, 5, VERSION, false); // BTS
        self.byte(0);
        self.code.extend([0x73, 0]); // JNC got
        let got_jump = self.code.len();
        self.code.extend([0xf3, 0x90]); // PAUSE
        self.ri(false, 5, RDX, 1); // SUB EDX, 1
        let back = retry as i64 - (self.code.len() as i64 + 2);
        self.code.extend([0x75, back as u8]); // JNZ retry
        self.code.extend([0xe9, 0, 0, 0, 0]); // JMP slow
        from.push(self.here());
        self.code[got_jump - 1] = (self.code.len() - got_jump) as u8;
    }

    fn leave_when(&mut self, condition: u8, from: &mut Vec<i64>) {
        self.code.extend([0x0f, 0x80 | condition, 0, 0, 0, 0]);
        from.push(self.here());
    }

    /// The low bytes of a register, or a zero, with zeros above them.
    fn low(&mut self, to: Reg, from: Option<Reg>, scale: u32) {
        match (from, scale) {
            (None, _) => self.number(to, 0),
            (Some(from), 0) => {
                self.opcode(0, false, 0x0fb6, to, 0, from, true);
                self.byte(0xc0 | (to & 7) << 3 | from & 7);
            }
            (Some(from), 1) => self.rr(false, 0x0fb7, to, from),
            (Some(from), _) => self.mov(scale == 3, to, from),
        }
    }

    fn load(&mut self, to: Reg, scale: u32, memory: Address) {
        let opcode = [0x0fb6, 0x0fb7, 0x8b, 0x8b][scale as usize];
        self.rm(0, scale == 3, opcode, to, memory, false);
    }

    /// The register, or a zero in RDX.
    fn or_zero(&mut self, reg: Option<Reg>) -> Reg {
        reg.unwrap_or_else(|| {
            self.number(RDX, 0);
            RDX
        })
    }

    /// An instruction of the host that reads and writes in one step, while the core has the version. `opcode` is the one for
    /// bytes.
    fn exchanges(&mut self, scale: u32, opcode: u32, reg: Reg, memory: Address) {
        self.place();
        self.places.last_mut().expect("it was just added").exchanges = true;
        self.byte(LOCK);
        let prefix = if scale == 1 { 0x66 } else { 0 };
        self.rm(prefix, scale == 3, opcode | u32::from(scale != 0), reg, memory, scale == 0);
    }

    /// RAX gets what was there, if it is `wanted`. Plain stores of others can still come in between.
    fn exchange(&mut self, kind: u32, scale: u32, wanted: bool, s: Option<Reg>, memory: Address) {
        match (kind, wanted) {
            (0 | 8, _) => {
                self.low(RAX, s, scale);
                self.exchanges(scale, if kind == 0 { 0x0fc0 } else { 0x86 }, RAX, memory);
            }
            (1..=3, false) => {
                self.low(RAX, s, scale);
                if kind == 1 {
                    self.rr(true, 0xf7, 2, RAX); // NOT
                }
                self.exchanges(scale, [0, 0x20, 0x30, 0x08][kind as usize], RAX, memory);
            }
            _ => {
                self.place();
                self.places.last_mut().expect("it was just added").exchanges = true;
                self.load(RAX, scale, memory);
                let again = self.code.len();
                self.low(RDX, s, scale);
                match kind {
                    1 => {
                        self.vex(true, 0, 2, RDX, RAX, RDX); // ANDN
                        self.code.extend([0xf2, 0xc0 | RDX << 3 | RAX]);
                    }
                    2 => self.rr(true, 0x33, RDX, RAX),
                    3 => self.rr(true, 0x0b, RDX, RAX),
                    _ => {
                        // SMAX (4), SMIN (5), UMAX (6), UMIN (7): compare operand (RDX) vs old (RAX).
                        match scale {
                            0 => {
                                self.opcode(0, false, 0x38, RAX, 0, RDX, false);
                                self.byte(0xc0 | RAX << 3 | RDX);
                            }
                            1 => {
                                self.opcode(0x66, false, 0x39, RAX, 0, RDX, false);
                                self.byte(0xc0 | RAX << 3 | RDX);
                            }
                            _ => self.rr(scale == 3, 0x39, RAX, RDX),
                        }
                        let cmov = [0x0f4c, 0x0f4f, 0x0f42, 0x0f47][(kind - 4) as usize];
                        self.rr(true, cmov, RDX, RAX);
                    }
                }
                self.exchanges(scale, 0x0fb0, RDX, memory);
                let distance = again as i64 - (self.code.len() as i64 + 2);
                self.code.extend([0x75, distance as u8]); // JNE
            }
        }
    }

    /// The size of what is marked, or 0 for nothing.
    fn size(&mut self, size: u8) {
        self.rm(0, false, 0xc6, 0, marked(offset_of!(Exclusive, size)), false);
        self.byte(size);
    }

    /// The accesses that did not work at once.
    pub(super) fn slow_code(&mut self) {
        for slow in std::mem::take(&mut self.slow) {
            slow.from.iter().for_each(|&from| self.arrive(from));
            self.held = slow.before;
            self.call_atomic(slow.op, slow.word, slow.pc, slow.now);
            self.held = slow.after;
            self.load_changed(changes(slow.op, slow.word));
            self.byte(0xe9);
            self.distance(slow.back);
        }
    }

    /// The interpreter's function does it, with all registers in the context.
    fn call_atomic(&mut self, op: Op, word: u32, pc: u64, now: usize) {
        self.write_all_back();
        self.number(RDX, word.into());
        let kind = ATOMIC.iter().position(|&known| known == op).expect("the caller has looked");
        self.number(RCX, kind as u64);
        self.byte(0xe8);
        self.distance(self.around.atomic);
        self.rr(false, 0x85, RAX, RAX);
        self.code.extend([0x74, 0]);
        let start = self.code.len();
        self.leave(pc, EXIT_ATOMIC | (now as u64 | (self.length as u64) << 8) << 8);
        self.code[start - 1] = (self.code.len() - start) as u8;
    }

    fn load_changed(&mut self, changed: u64) {
        for reg in POOL {
            if let Some(held) = self.held.general[reg as usize]
                && changed >> held.guest & 1 == 1
            {
                self.rm(0, true, 0x8b, reg, Self::slot(held.guest as usize), false);
            }
        }
    }
}

/// The version, once its address is in RCX.
const VERSION: Address = Address { base: RCX, index: None, offset: 0 };

/// A field of what is marked.
fn marked(offset: usize) -> Address {
    Block::context(offset_of!(ThreadContext, exclusive) + offset)
}
