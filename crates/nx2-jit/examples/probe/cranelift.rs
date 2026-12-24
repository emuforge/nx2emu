//! A first translator from a block to Cranelift, for the operations that a game's start runs most.
//!
//! Guest memory is accessed directly in the host's view of it. Blocks go from one to the next with tail calls.

use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::{CondCode, IntCC};
use cranelift_codegen::ir::types::{I8, I16, I32, I64};
use cranelift_codegen::ir::{
    AbiParam, InstBuilder, MemFlags, SigRef, SourceLoc, Type, UserFuncName, Value,
};
use cranelift_codegen::isa::{CallConv, OwnedTargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, Final, MachSrcLoc};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use nx2_cpu::{Op, decode};

use crate::{
    EXIT_LINK, REG_BUDGET, REG_NZCV, REG_PC, REG_SP, REG_TPIDR, SLOTS, Translated, Unsupported,
    system_register,
};

pub struct Translator {
    isa: OwnedTargetIsa,
    context: Context,
    builder: FunctionBuilderContext,
}

pub const fn bits(word: u32, low: u32, count: u32) -> u32 {
    word >> low & ((1 << count) - 1)
}

pub const fn bit(word: u32, n: u32) -> bool {
    word >> n & 1 == 1
}

pub const fn sign_extend(value: u32, size: u32) -> i64 {
    ((value as u64) << (64 - size)) as i64 >> (64 - size)
}

/// Where the flags come from. Most are never looked at, and most others only by one condition.
#[derive(Clone, Copy)]
enum Flags {
    /// They are still in the thread's registers.
    Loaded,
    /// a + b = r
    Add(Value, Value, Value),
    /// a - b = r
    Sub(Value, Value, Value),
    Logic(Value),
    /// N, Z, C and V as 0 or 1.
    Each([Value; 4]),
}

struct Block<'a> {
    f: FunctionBuilder<'a>,
    registers: Value,
    memory: Value,
    tables: Value,
    signature: SigRef,
    first_link: u32,
    links: u32,
    x: [Option<Value>; 32],
    changed: u32,
    flags: Flags,
    pc: u64,
}

impl Translator {
    pub fn new(optimise: bool) -> Self {
        let mut flags = settings::builder();
        flags.set("opt_level", if optimise { "speed" } else { "none" }).expect("a setting");
        flags.set("enable_verifier", "false").expect("a setting");
        // Its tail calls need them.
        flags.set("preserve_frame_pointers", "true").expect("a setting");
        let isa = cranelift_native::builder()
            .expect("a host that Cranelift knows")
            .finish(settings::Flags::new(flags))
            .expect("settings that go together");
        Self { isa, context: Context::new(), builder: FunctionBuilderContext::new() }
    }

    /// The code of one block: a function with Cranelift's calling convention for tail calls, whose arguments are the
    /// registers, the view of guest memory and the tables, in RDI, RSI and RDX.
    pub fn translate(
        &mut self,
        pc: u64,
        words: &[u32],
        first_link: u32,
    ) -> Result<Translated, Unsupported> {
        let code = self.compile(pc, words, first_link);
        if code.is_err() {
            // It still has parts of the function that was given up.
            self.builder = FunctionBuilderContext::new();
        }
        code
    }

    fn compile(
        &mut self,
        pc: u64,
        words: &[u32],
        first_link: u32,
    ) -> Result<Translated, Unsupported> {
        self.context.clear();
        let function = &mut self.context.func;
        function.name = UserFuncName::user(0, 0);
        function.signature.call_conv = CallConv::Tail;
        function.signature.params.extend([AbiParam::new(I64); 3]);
        function.signature.returns.push(AbiParam::new(I64));
        let signature = function.signature.clone();
        let mut f = FunctionBuilder::new(function, &mut self.builder);
        let entry = f.create_block();
        f.append_block_params_for_function_params(entry);
        f.switch_to_block(entry);
        f.seal_block(entry);
        let [registers, memory, tables] = [0, 1, 2].map(|n| f.block_params(entry)[n]);
        let signature = f.import_signature(signature);
        let x = [None; 32];
        let mut block = Block {
            f,
            registers,
            memory,
            tables,
            signature,
            first_link,
            links: 0,
            x,
            changed: 0,
            flags: Flags::Loaded,
            pc,
        };
        block.take_time(words.len());
        let mut ended = false;
        for (n, &word) in words.iter().enumerate() {
            let op = decode(word).ok_or(Unsupported(None))?;
            block.f.set_srcloc(SourceLoc::new(n as u32));
            ended = block.instruction(op, word)?;
            block.pc += 4;
        }
        if !ended {
            block.flush();
            block.go_on(block.pc);
        }
        let links = block.links;
        block.f.seal_all_blocks();
        block.f.finalize();
        self.context
            .compile(&*self.isa, &mut ControlPlane::default())
            .expect("Cranelift compiles it");
        let code = self.context.compiled_code().expect("it was compiled");
        assert!(code.buffer.relocs().is_empty(), "code that calls nothing");
        let place = |place: &MachSrcLoc<Final>| {
            (place.start, pc.wrapping_add(4 * u64::from(place.loc.bits())))
        };
        let places = code.buffer.get_srclocs_sorted().iter().map(place).collect();
        Ok(Translated { code: code.code_buffer().to_vec(), stubs: Vec::new(), links, places })
    }
}

impl Block<'_> {
    fn number(&mut self, value: u64) -> Value {
        self.f.ins().iconst(I64, value.cast_signed())
    }

    fn register(&mut self, n: u32) -> Value {
        if let Some(value) = self.x[n as usize] {
            return value;
        }
        let at = 8 * n as i32;
        let value = self.f.ins().load(I64, MemFlags::trusted(), self.registers, at);
        self.x[n as usize] = Some(value);
        value
    }

    fn set(&mut self, n: u32, value: Value) {
        self.x[n as usize] = Some(value);
        self.changed |= 1 << n;
    }

    /// Xn or the stack pointer.
    fn x_or_sp(&mut self, n: u32) -> Value {
        self.register(if n == 31 { REG_SP as u32 } else { n })
    }

    fn x(&mut self, n: u32) -> Value {
        if n == 31 { self.number(0) } else { self.register(n) }
    }

    fn narrow(&mut self, value: Value, ty: Type) -> Value {
        if ty == I64 { value } else { self.f.ins().ireduce(I32, value) }
    }

    fn widen(&mut self, value: Value) -> Value {
        if self.f.func.dfg.value_type(value) == I64 {
            value
        } else {
            self.f.ins().uextend(I64, value)
        }
    }

    fn operand(&mut self, n: u32, ty: Type) -> Value {
        let value = self.x(n);
        self.narrow(value, ty)
    }

    fn set_x(&mut self, n: u32, value: Value) {
        if n != 31 {
            let value = self.widen(value);
            self.set(n, value);
        }
    }

    fn set_x_or_sp(&mut self, n: u32, value: Value) {
        let value = self.widen(value);
        self.set(if n == 31 { REG_SP as u32 } else { n }, value);
    }

    fn shift(&mut self, value: Value, kind: u32, by: u32) -> Value {
        let by = i64::from(by);
        match kind {
            _ if by == 0 => value,
            0 => self.f.ins().ishl_imm(value, by),
            1 => self.f.ins().ushr_imm(value, by),
            2 => self.f.ins().sshr_imm(value, by),
            _ => self.f.ins().rotr_imm(value, by),
        }
    }

    fn extend(&mut self, value: Value, option: u32, by: u32) -> Value {
        let left = i64::from(64 - (8 << (option & 3)));
        let value = if left == 0 {
            value
        } else {
            let top = self.f.ins().ishl_imm(value, left);
            if option & 4 != 0 {
                self.f.ins().sshr_imm(top, left)
            } else {
                self.f.ins().ushr_imm(top, left)
            }
        };
        self.shift(value, 0, by)
    }

    /// N, Z, C and V as 0 or 1.
    fn each(&mut self) -> [Value; 4] {
        let sign = |f: &mut FunctionBuilder, r| f.ins().icmp_imm(IntCC::SignedLessThan, r, 0);
        let zero = |f: &mut FunctionBuilder, r| f.ins().icmp_imm(IntCC::Equal, r, 0);
        let f = &mut self.f;
        let each = match self.flags {
            Flags::Each(each) => return each,
            Flags::Loaded => {
                let at = 8 * REG_NZCV as i32;
                let all = f.ins().load(I32, MemFlags::trusted(), self.registers, at);
                [31, 30, 29, 28].map(|n| {
                    let low = f.ins().ushr_imm(all, n);
                    let one = f.ins().band_imm(low, 1);
                    f.ins().ireduce(I8, one)
                })
            }
            Flags::Add(a, b, r) => {
                let (from_a, from_b) = (f.ins().bxor(r, a), f.ins().bxor(r, b));
                let both = f.ins().band(from_a, from_b);
                let carry = f.ins().icmp(IntCC::UnsignedLessThan, r, a);
                [sign(f, r), zero(f, r), carry, sign(f, both)]
            }
            Flags::Sub(a, b, r) => {
                let (operands, from_a) = (f.ins().bxor(a, b), f.ins().bxor(r, a));
                let both = f.ins().band(operands, from_a);
                let carry = f.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b);
                [sign(f, r), zero(f, r), carry, sign(f, both)]
            }
            Flags::Logic(r) => {
                let none = f.ins().iconst(I8, 0);
                [sign(f, r), zero(f, r), none, none]
            }
        };
        self.flags = Flags::Each(each);
        each
    }

    /// Whether a condition holds, as 0 or 1.
    fn condition(&mut self, code: u32) -> Value {
        use IntCC::{
            Equal, SignedGreaterThan, SignedGreaterThanOrEqual, UnsignedGreaterThan,
            UnsignedGreaterThanOrEqual,
        };
        let (kind, inverted) = (code >> 1, code & 1 == 1 && code != 15);
        if kind == 7 {
            return self.f.ins().iconst(I8, 1);
        }
        let direct = match (self.flags, kind) {
            (Flags::Sub(a, b, _), 0) => Some((Equal, a, b)),
            (Flags::Sub(a, b, _), 1) => Some((UnsignedGreaterThanOrEqual, a, b)),
            (Flags::Sub(a, b, _), 4) => Some((UnsignedGreaterThan, a, b)),
            (Flags::Sub(a, b, _), 5) => Some((SignedGreaterThanOrEqual, a, b)),
            (Flags::Sub(a, b, _), 6) => Some((SignedGreaterThan, a, b)),
            _ => None,
        };
        if let Some((compare, a, b)) = direct {
            let compare = if inverted { compare.complement() } else { compare };
            return self.f.ins().icmp(compare, a, b);
        }
        // Only what the condition needs is left after dead code is gone.
        let before = self.flags;
        let [n, z, c, v] = self.each();
        self.flags = before;
        let f = &mut self.f;
        let holds = match kind {
            0 => z,
            1 => c,
            2 => n,
            3 => v,
            4 => {
                let not_zero = f.ins().bxor_imm(z, 1);
                f.ins().band(c, not_zero)
            }
            _ => {
                let differ = f.ins().bxor(n, v);
                let same = f.ins().bxor_imm(differ, 1);
                if kind == 5 {
                    same
                } else {
                    let not_zero = f.ins().bxor_imm(z, 1);
                    f.ins().band(same, not_zero)
                }
            }
        };
        if inverted { f.ins().bxor_imm(holds, 1) } else { holds }
    }

    /// The access of a load or store of one X or W register.
    fn transfer(&mut self, word: u32, address: Value) {
        let (register, size) = (bits(word, 0, 5), bits(word, 30, 2));
        let at = self.f.ins().iadd(self.memory, address);
        let flags = MemFlags::new();
        match bits(word, 22, 2) {
            0 => {
                let value = self.x(register);
                self.store(size, value, at, 0);
            }
            kind => {
                let ins = self.f.ins();
                let value = match (size, kind) {
                    (0, 1) => ins.uload8(I64, flags, at, 0),
                    (1, 1) => ins.uload16(I64, flags, at, 0),
                    (2, 1) => ins.uload32(flags, at, 0),
                    (3, _) => ins.load(I64, flags, at, 0),
                    (0, 2) => ins.sload8(I64, flags, at, 0),
                    (1, 2) => ins.sload16(I64, flags, at, 0),
                    (2, _) => ins.sload32(flags, at, 0),
                    (0, _) => ins.sload8(I32, flags, at, 0),
                    _ => ins.sload16(I32, flags, at, 0),
                };
                self.set_x(register, value);
            }
        }
    }

    fn store(&mut self, size: u32, value: Value, at: Value, offset: i32) {
        let flags = MemFlags::new();
        match size {
            0 => self.f.ins().istore8(flags, value, at, offset),
            1 => self.f.ins().istore16(flags, value, at, offset),
            2 => self.f.ins().istore32(flags, value, at, offset),
            _ => self.f.ins().store(flags, value, at, offset),
        };
    }

    /// Does one instruction, and says whether it was the end of the block.
    fn instruction(&mut self, op: Op, word: u32) -> Result<bool, Unsupported> {
        let ty = if bit(word, 31) { I64 } else { I32 };
        let size = ty.bits();
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let next = self.pc.wrapping_add(4);
        let pc = self.pc;
        let jump = |field, size| pc.wrapping_add_signed(sign_extend(field, size) << 2);
        match op {
            Op::Hint | Op::Prfm => {}
            Op::Adr => {
                let offset = sign_extend(bits(word, 5, 19) << 2 | bits(word, 29, 2), 21);
                let address = if bit(word, 31) {
                    (pc & !0xfff).wrapping_add_signed(offset << 12)
                } else {
                    pc.wrapping_add_signed(offset)
                };
                let address = self.number(address);
                self.set_x(d, address);
            }
            Op::AddSubImm | Op::AddSubShift | Op::AddSubExt => {
                let (a, b) = match op {
                    Op::AddSubImm => {
                        let by = u64::from(bits(word, 10, 12)) << (12 * bits(word, 22, 1));
                        (self.x_or_sp(n), self.f.ins().iconst(ty, by.cast_signed()))
                    }
                    Op::AddSubShift => {
                        let b = self.operand(m, ty);
                        (self.x(n), self.shift(b, bits(word, 22, 2), bits(word, 10, 6)))
                    }
                    _ => {
                        let b = self.x(m);
                        let b = self.extend(b, bits(word, 13, 3), bits(word, 10, 3));
                        (self.x_or_sp(n), self.narrow(b, ty))
                    }
                };
                let a = self.narrow(a, ty);
                let subtract = bit(word, 30);
                let r = if subtract { self.f.ins().isub(a, b) } else { self.f.ins().iadd(a, b) };
                if bit(word, 29) {
                    self.flags = if subtract { Flags::Sub(a, b, r) } else { Flags::Add(a, b, r) };
                    self.set_x(d, r);
                } else if op == Op::AddSubShift {
                    self.set_x(d, r);
                } else {
                    self.set_x_or_sp(d, r);
                }
            }
            Op::LogicImm | Op::LogicShift => {
                let a = self.operand(n, ty);
                let mut b = if op == Op::LogicImm {
                    let mask = bit_mask(word).cast_signed();
                    self.f.ins().iconst(ty, if ty == I64 { mask } else { mask & 0xffff_ffff })
                } else {
                    let b = self.operand(m, ty);
                    self.shift(b, bits(word, 22, 2), bits(word, 10, 6))
                };
                if op == Op::LogicShift && bit(word, 21) {
                    b = self.f.ins().bnot(b);
                }
                let opcode = bits(word, 29, 2);
                let r = match opcode {
                    1 => self.f.ins().bor(a, b),
                    2 => self.f.ins().bxor(a, b),
                    _ => self.f.ins().band(a, b),
                };
                if opcode == 3 {
                    self.flags = Flags::Logic(r);
                }
                if op == Op::LogicImm && opcode != 3 {
                    self.set_x_or_sp(d, r);
                } else {
                    self.set_x(d, r);
                }
            }
            Op::MovWide => {
                let by = 16 * bits(word, 21, 2);
                let value = u64::from(bits(word, 5, 16)) << by;
                let mask = if ty == I64 { u64::MAX } else { 0xffff_ffff };
                let r = match bits(word, 29, 2) {
                    0 => self.number(!value & mask),
                    2 => self.number(value),
                    _ => {
                        let old = self.x(d);
                        let keep = mask & !(0xffff << by);
                        let kept = self.f.ins().band_imm(old, keep.cast_signed());
                        self.f.ins().bor_imm(kept, value.cast_signed())
                    }
                };
                self.set_x(d, r);
            }
            Op::Bitfield => {
                let (r, s) = (bits(word, 16, 6), bits(word, 10, 6));
                let source = self.operand(n, ty);
                let (length, from, to) =
                    if s >= r { (s - r + 1, r, 0) } else { (s + 1, 0, size - r) };
                let kind = bits(word, 29, 2);
                let top = size - length - from;
                let result = if kind == 1 {
                    let ones = (u64::MAX >> (64 - length)).cast_signed();
                    let old = self.operand(d, ty);
                    let mask = |bits: i64| if ty == I64 { bits } else { bits & 0xffff_ffff };
                    let low = self.shift(source, 1, from);
                    let field = self.f.ins().band_imm(low, mask(ones));
                    let field = self.shift(field, 0, to);
                    let kept = self.f.ins().band_imm(old, mask(!(ones << to)));
                    self.f.ins().bor(kept, field)
                } else {
                    // To the top, so that the bits above it go, and then down to its place.
                    let high = self.shift(source, 0, top);
                    self.shift(high, if kind == 0 { 2 } else { 1 }, size - length - to)
                };
                self.set_x(d, result);
            }
            Op::Extr => {
                let by = bits(word, 10, 6);
                let (high, low) = (self.operand(n, ty), self.operand(m, ty));
                let r = if by == 0 {
                    low
                } else {
                    let (high, low) = (self.shift(high, 0, size - by), self.shift(low, 1, by));
                    self.f.ins().bor(high, low)
                };
                self.set_x(d, r);
            }
            Op::CondCmp => {
                let holds = self.condition(bits(word, 12, 4));
                let a = self.operand(n, ty);
                let b = if bit(word, 11) {
                    self.f.ins().iconst(ty, i64::from(m))
                } else {
                    self.operand(m, ty)
                };
                self.flags = if bit(word, 30) {
                    Flags::Sub(a, b, self.f.ins().isub(a, b))
                } else {
                    Flags::Add(a, b, self.f.ins().iadd(a, b))
                };
                let compared = self.each();
                let mut each = compared;
                for (n, flag) in each.iter_mut().enumerate() {
                    let other = self.f.ins().iconst(I8, i64::from(word >> (3 - n) & 1));
                    *flag = self.f.ins().select(holds, *flag, other);
                }
                self.flags = Flags::Each(each);
            }
            Op::CondSel => {
                let holds = self.condition(bits(word, 12, 4));
                let (a, mut b) = (self.operand(n, ty), self.operand(m, ty));
                if bit(word, 30) {
                    b = self.f.ins().bnot(b);
                }
                if bit(word, 10) {
                    b = self.f.ins().iadd_imm(b, 1);
                }
                let r = self.f.ins().select(holds, a, b);
                self.set_x(d, r);
            }
            Op::Div => {
                let (a, b) = (self.operand(n, ty), self.operand(m, ty));
                let (one, none) = (self.f.ins().iconst(ty, 1), self.f.ins().iconst(ty, 0));
                let by_zero = self.f.ins().icmp_imm(IntCC::Equal, b, 0);
                let mut safe = self.f.ins().select(by_zero, one, b);
                let r = if bit(word, 10) {
                    // The host traps for the lowest number by -1.
                    let by_minus = self.f.ins().icmp_imm(IntCC::Equal, b, -1);
                    safe = self.f.ins().select(by_minus, one, safe);
                    let quotient = self.f.ins().sdiv(a, safe);
                    let minus = self.f.ins().ineg(a);
                    self.f.ins().select(by_minus, minus, quotient)
                } else {
                    self.f.ins().udiv(a, safe)
                };
                let r = self.f.ins().select(by_zero, none, r);
                self.set_x(d, r);
            }
            Op::ShiftReg => {
                let (a, by) = (self.operand(n, ty), self.operand(m, ty));
                let r = match bits(word, 10, 2) {
                    0 => self.f.ins().ishl(a, by),
                    1 => self.f.ins().ushr(a, by),
                    2 => self.f.ins().sshr(a, by),
                    _ => self.f.ins().rotr(a, by),
                };
                self.set_x(d, r);
            }
            Op::Rbit | Op::Clz => {
                let a = self.operand(n, ty);
                let r = if op == Op::Clz { self.f.ins().clz(a) } else { self.f.ins().bitrev(a) };
                self.set_x(d, r);
            }
            Op::Madd | Op::MaddLong => {
                let (a, b, c) = if op == Op::Madd {
                    (self.operand(n, ty), self.operand(m, ty), self.operand(bits(word, 10, 5), ty))
                } else {
                    let (a, b) = (self.operand(n, I32), self.operand(m, I32));
                    let c = self.x(bits(word, 10, 5));
                    let f = &mut self.f;
                    if bit(word, 23) {
                        (f.ins().uextend(I64, a), f.ins().uextend(I64, b), c)
                    } else {
                        (f.ins().sextend(I64, a), f.ins().sextend(I64, b), c)
                    }
                };
                let product = self.f.ins().imul(a, b);
                let r = if bit(word, 15) {
                    self.f.ins().isub(c, product)
                } else {
                    self.f.ins().iadd(c, product)
                };
                self.set_x(d, r);
            }
            Op::MulHigh => {
                let (a, b) = (self.x(n), self.x(m));
                let r = if bit(word, 23) {
                    self.f.ins().umulhi(a, b)
                } else {
                    self.f.ins().smulhi(a, b)
                };
                self.set_x(d, r);
            }
            Op::LdStUnsigned => {
                let offset = i64::from(bits(word, 10, 12)) << bits(word, 30, 2);
                let base = self.x_or_sp(n);
                let address = self.f.ins().iadd_imm(base, offset);
                self.transfer(word, address);
            }
            Op::LdStUnscaled | Op::LdStIndexed => {
                let base = self.x_or_sp(n);
                let after = self.f.ins().iadd_imm(base, sign_extend(bits(word, 12, 9), 9));
                if op == Op::LdStIndexed && n == d && n != 31 {
                    return Err(Unsupported(Some(op)));
                }
                let before = op == Op::LdStUnscaled || bit(word, 11);
                self.transfer(word, if before { after } else { base });
                if op == Op::LdStIndexed {
                    self.set_x_or_sp(n, after);
                }
            }
            Op::LdStReg => {
                let by = if bit(word, 12) { bits(word, 30, 2) } else { 0 };
                let (base, offset) = (self.x_or_sp(n), self.x(m));
                let offset = self.extend(offset, bits(word, 13, 3), by);
                let address = self.f.ins().iadd(base, offset);
                self.transfer(word, address);
            }
            Op::Pair => {
                let kind = bits(word, 30, 2);
                let size = if kind == 2 { 3 } else { 2 };
                let (first, second) = (d, bits(word, 10, 5));
                let (load, mode) = (bit(word, 22), bits(word, 23, 2));
                let write_back = mode & 1 == 1;
                if load && first == second || write_back && n != 31 && (n == first || n == second) {
                    return Err(Unsupported(Some(op)));
                }
                let offset = sign_extend(bits(word, 15, 7), 7) << size;
                let base = self.x_or_sp(n);
                let after = self.f.ins().iadd_imm(base, offset);
                let address = if mode == 1 { base } else { after };
                let at = self.f.ins().iadd(self.memory, address);
                let flags = MemFlags::new();
                if load {
                    let values = [0, 1 << size].map(|offset| match kind {
                        0 => self.f.ins().uload32(flags, at, offset),
                        1 => self.f.ins().sload32(flags, at, offset),
                        _ => self.f.ins().load(I64, flags, at, offset),
                    });
                    self.set_x(first, values[0]);
                    self.set_x(second, values[1]);
                } else {
                    let values = [self.x(first), self.x(second)];
                    self.store(size, values[0], at, 0);
                    self.store(size, values[1], at, 1 << size);
                }
                if write_back {
                    self.set_x_or_sp(n, after);
                }
            }
            Op::Ldar => {
                let ty = [I8, I16, I32, I64][bits(word, 30, 2) as usize];
                let base = self.x_or_sp(n);
                let at = self.f.ins().iadd(self.memory, base);
                let value = self.f.ins().atomic_load(ty, MemFlags::new(), at);
                self.set_x(d, value);
            }
            Op::Stlr => {
                let ty = [I8, I16, I32, I64][bits(word, 30, 2) as usize];
                let (base, value) = (self.x_or_sp(n), self.x(d));
                let at = self.f.ins().iadd(self.memory, base);
                let value = if ty == I64 { value } else { self.f.ins().ireduce(ty, value) };
                self.f.ins().atomic_store(MemFlags::new(), value, at);
            }
            Op::Mrs => {
                let register = system_register(word).ok_or(Unsupported(Some(op)))?;
                let at = 8 * (REG_TPIDR + register) as i32;
                let value = self.f.ins().load(I64, MemFlags::trusted(), self.registers, at);
                self.set_x(d, value);
            }
            Op::B => {
                if bit(word, 31) {
                    let link = self.number(next);
                    self.set_x(30, link);
                }
                self.flush();
                self.go_on(jump(bits(word, 0, 26), 26));
                return Ok(true);
            }
            Op::BCond | Op::Cbz | Op::Tbz => {
                let compare = if bit(word, 24) { IntCC::NotEqual } else { IntCC::Equal };
                let (holds, target) = match op {
                    Op::BCond => (self.condition(bits(word, 0, 4)), jump(bits(word, 5, 19), 19)),
                    Op::Cbz => {
                        let value = self.operand(d, ty);
                        (self.f.ins().icmp_imm(compare, value, 0), jump(bits(word, 5, 19), 19))
                    }
                    _ => {
                        let mask = 1_u64 << (bits(word, 31, 1) << 5 | bits(word, 19, 5));
                        let value = self.x(d);
                        let one = self.f.ins().band_imm(value, mask.cast_signed());
                        (self.f.ins().icmp_imm(compare, one, 0), jump(bits(word, 5, 14), 14))
                    }
                };
                self.flush();
                let (yes, no) = (self.f.create_block(), self.f.create_block());
                self.f.ins().brif(holds, yes, &[], no, &[]);
                self.f.switch_to_block(yes);
                self.go_on(target);
                self.f.switch_to_block(no);
                self.go_on(next);
                return Ok(true);
            }
            Op::BranchReg => {
                let kind = bits(word, 21, 2);
                let target = self.x(if kind == 2 && bit(word, 11) { 30 } else { n });
                if kind == 1 {
                    let link = self.number(next);
                    self.set_x(30, link);
                }
                self.flush();
                self.look_up(target);
                return Ok(true);
            }
            Op::Svc | Op::Brk => {
                self.flush();
                let (after, kind) = if op == Op::Svc { (next, 1) } else { (pc, 2) };
                let after = self.number(after);
                self.leave(after, kind | u64::from(bits(word, 5, 16)) << 8);
                return Ok(true);
            }
            _ => return Err(Unsupported(Some(op))),
        }
        Ok(false)
    }

    /// Goes back before anything is done when the time is up, and takes the time for the block if not.
    fn take_time(&mut self, instructions: usize) {
        let (trusted, at) = (MemFlags::trusted(), 8 * REG_BUDGET as i32);
        let budget = self.f.ins().load(I64, trusted, self.registers, at);
        let rest = self.f.ins().iadd_imm(budget, -(instructions as i64));
        let late = self.f.ins().icmp_imm(IntCC::SignedLessThan, rest, 0);
        let (leave, go) = (self.f.create_block(), self.f.create_block());
        self.f.set_cold_block(leave);
        self.f.ins().brif(late, leave, &[], go, &[]);
        self.f.switch_to_block(leave);
        let pc = self.number(self.pc);
        self.leave(pc, 0);
        self.f.switch_to_block(go);
        self.f.ins().store(trusted, rest, self.registers, at);
    }

    /// Writes back what has changed.
    fn flush(&mut self) {
        let trusted = MemFlags::trusted();
        for n in 0..32 {
            if self.changed >> n & 1 == 1 {
                let value = self.x[n].expect("a register that has changed");
                self.f.ins().store(trusted, value, self.registers, 8 * n as i32);
            }
        }
        if !matches!(self.flags, Flags::Loaded) {
            let mut all = self.f.ins().iconst(I32, 0);
            for (n, flag) in self.each().into_iter().enumerate() {
                let flag = self.f.ins().uextend(I32, flag);
                let flag = self.f.ins().ishl_imm(flag, 31 - n as i64);
                all = self.f.ins().bor(all, flag);
            }
            self.f.ins().store(trusted, all, self.registers, 8 * REG_NZCV as i32);
        }
    }

    /// Leaves with a number.
    fn leave(&mut self, pc: Value, exit: u64) {
        self.f.ins().store(MemFlags::trusted(), pc, self.registers, 8 * REG_PC as i32);
        let exit = self.number(exit);
        self.f.ins().return_(&[exit]);
    }

    /// Goes to the code at an address when `known`, and leaves if not.
    fn go(&mut self, known: Value, code: impl FnOnce(&mut Self) -> Value, pc: Value, exit: u64) {
        let (go, leave) = (self.f.create_block(), self.f.create_block());
        self.f.set_cold_block(leave);
        self.f.ins().brif(known, go, &[], leave, &[]);
        self.f.switch_to_block(go);
        let code = code(self);
        let arguments = [self.registers, self.memory, self.tables];
        self.f.ins().return_call_indirect(self.signature, code, &arguments);
        self.f.switch_to_block(leave);
        self.leave(pc, exit);
    }

    /// Goes to the block at `target` when its link is known.
    fn go_on(&mut self, target: u64) {
        let link = self.first_link + self.links;
        self.links += 1;
        let at = SLOTS as i32 + 8 * link as i32;
        let code = self.f.ins().load(I64, MemFlags::trusted(), self.tables, at);
        let target = self.number(target);
        self.go(code, |_| code, target, EXIT_LINK | u64::from(link) << 8);
    }

    /// Goes to the block at an address when the table has it.
    fn look_up(&mut self, target: Value) {
        let trusted = MemFlags::trusted();
        let offset = self.f.ins().ishl_imm(target, 2);
        let offset = self.f.ins().band_imm(offset, 0xf_fff0);
        let entry = self.f.ins().iadd(self.tables, offset);
        let address = self.f.ins().load(I64, trusted, entry, 0);
        let known = self.f.ins().icmp(IntCC::Equal, address, target);
        self.go(known, |s| s.f.ins().load(I64, trusted, entry, 8), target, 0);
    }
}

/// The mask of a logical immediate.
pub fn bit_mask(word: u32) -> u64 {
    let (n, rotate, ones) = (bits(word, 22, 1), bits(word, 16, 6), bits(word, 10, 6));
    let length = 31 - (n << 6 | (!ones & 0x3f)).leading_zeros();
    let size = 1 << length;
    let (ones, rotate) = (ones & (size - 1), rotate & (size - 1));
    let mut mask = u64::MAX >> (63 - ones);
    let mut filled = size;
    while filled < 64 {
        mask |= mask << filled;
        filled *= 2;
    }
    mask.rotate_right(rotate)
}
