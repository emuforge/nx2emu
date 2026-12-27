//! `video_core/macro_turing_jit.h` (upstream reference): every instruction of the macro memory compiled once, each a block that falls
//! through to the next one, with branches and loops through a table.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Different from the upstream reference:
// - all registers are read without a call, and what code reads itself is asked for again after each write;
// - the source registers of both operations are checked before the first one does something, as the interpreter does;
// - instructions are counted, and not only jumps, so that a loop without an end stops as early as in the interpreter;
// - the bound of the data is its length.
// Left out is the second program that notes the instruction of an error (`trace_pc`), which only a trace (upstream reference) asks for.

use std::mem::offset_of;

use super::{Error, Host, Instruction};
use crate::assembler::{Address, Assembler, RAX, RCX, RDX, Reg};

/// What code works on. The pointers are good until the next call of `emit`, which sets them again.
#[repr(C)]
struct State {
    regs: [u32; 24],
    carry: u32,
    method: u32,
    increment: u32,
    loop_count: u32,
    loop_start: u32,
    loop_end: u32,
    next_pc: u32,
    /// Instructions that may still run, and where the ones that are not counted yet begin.
    steps: u32,
    entered: u32,
    start: u32,
    consumed: u32,
    params_size: u32,
    end_next: u8,
    stopped: u8,
    cancel_end: u8,
    scratch_x: u32,
    scratch_y: u32,
    params: *const u32,
    data: *mut u32,
    data_size: u32,
    /// Writes that were left out.
    left_out: u32,
    user: *mut (),
    emit: extern "C" fn(*mut State, u32, u32) -> bool,
    read_reg: extern "C" fn(*mut State, u32) -> u32,
    values: *const u32,
    values_size: u32,
    /// Per-register fast-read mask (`0` calls `read_reg`, non-zero reads `values` directly).
    fast_read: *const u8,
    fast_read_size: u32,
    /// How many methods can be left out at most, and for which there is not 0 here.
    unchanged_size: u32,
    unchanged: *const u8,
    /// Null when there is none.
    shadow: *const u32,
}

/// Where `State::user` points to.
struct Call<'a, H> {
    host: &'a mut H,
    /// Borrowed parameter slice when `using_fifo` is false (avoids copying macro parameters).
    initial: &'a [u32],
    fifo: &'a mut Vec<u32>,
    using_fifo: bool,
    data: &'a mut [u32],
}

impl<H: Host> Call<'_, H> {
    /// Gives code the pointers to what may have moved or changed.
    fn refresh(&mut self, state: &mut State) {
        if self.using_fifo {
            state.params = self.fifo.as_ptr();
            state.params_size = self.fifo.len() as u32;
        } else {
            state.params = self.initial.as_ptr();
            state.params_size = self.initial.len() as u32;
        }
        state.data = self.data.as_mut_ptr();
        state.data_size = self.data.len() as u32;
        let registers = self.host.registers();
        state.values = registers.values.as_ptr();
        state.values_size = registers.values.len() as u32;
        state.fast_read = std::ptr::null();
        state.fast_read_size = 0;
        if let Some(mask) = registers.fast_read {
            state.fast_read = mask.as_ptr();
            state.fast_read_size = mask.len().min(registers.values.len()) as u32;
        }
        state.unchanged_size = 0;
        if let Some(unchanged) = registers.unchanged {
            let shadow = unchanged.shadow.map_or(usize::MAX, <[u32]>::len);
            let size = unchanged.methods.len().min(registers.values.len()).min(shadow);
            state.unchanged_size = size as u32;
            state.unchanged = unchanged.methods.as_ptr();
            state.shadow = unchanged.shadow.map_or(std::ptr::null(), <[u32]>::as_ptr);
        }
    }
}

/// `SHADOW_RAM_CONTROL`: the only 3D register write that changes `unchanged`/`shadow` fast-skip.
const SHADOW_RAM_CONTROL_METHOD: u32 = 0x49;

/// `CallEmit`. A panic in here ends the process, as it cannot go through generated code.
extern "C" fn emit<H: Host>(state: *mut State, method: u32, value: u32) -> bool {
    // SAFETY: `run` gives code its own state, and nothing else uses it while this runs.
    let state = unsafe { &mut *state };
    // SAFETY: it is the `Call` of the `run` that this is called from, of the same type. Code is the only one that uses what
    // the `Call` borrows, through pointers that `refresh` makes anew.
    let call = unsafe { &mut *state.user.cast::<Call<'_, H>>() };
    let prev_fifo_len = call.fifo.len();
    let is_done = call.host.write(method, value, call.fifo, call.data);
    if call.fifo.len() != prev_fifo_len {
        if !call.using_fifo {
            // Splice initial borrowed params before any DMA_READ_FIFOED words appended to `fifo`.
            call.fifo.splice(0..0, call.initial.iter().copied());
            call.using_fifo = true;
        }
        state.params = call.fifo.as_ptr();
        state.params_size = call.fifo.len() as u32;
    }
    if method == SHADOW_RAM_CONTROL_METHOD {
        call.refresh(state);
    }
    is_done
}

/// Slow-path register read callback (`fast_read_mask[method] == 0`), e.g. lazy `FrontRegister`.
extern "C" fn read_reg<H: Host>(state: *mut State, method: u32) -> u32 {
    // SAFETY: `run` gives code its own state, and nothing else uses it while this runs.
    let state = unsafe { &mut *state };
    // SAFETY: `state.user` points to the `Call` of the active `run` invocation of the same `H`.
    let call = unsafe { &mut *state.user.cast::<Call<'_, H>>() };
    let value = call.host.read_register(method);
    call.refresh(state);
    value
}

type Entry = extern "C" fn(*mut State) -> u32;

/// Compiled macro memory.
pub struct Program {
    memory: *mut libc::c_void,
    size: usize,
}

// SAFETY: nobody writes the memory once it is made.
unsafe impl Send for Program {}
// SAFETY: as above.
unsafe impl Sync for Program {}

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: it is its own mapping, and its code runs only while `self` is borrowed.
        unsafe { libc::munmap(self.memory, self.size) };
    }
}

impl Program {
    /// Compiles `code`. `None` when the host's processor is too old, or gives no memory for code.
    #[must_use]
    pub fn new(code: &[Instruction]) -> Option<Self> {
        if !crate::host_can() {
            return None;
        }
        let Code { mut bytes, table } = Generator::generate(code);
        let size = bytes.len();
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        let writable = libc::PROT_READ | libc::PROT_WRITE;
        // SAFETY: it is a new mapping, which replaces none.
        let memory = unsafe { libc::mmap(std::ptr::null_mut(), size, writable, flags, -1, 0) };
        if memory == libc::MAP_FAILED {
            return None;
        }
        let program = Self { memory, size };
        for entry in bytes[table..].as_chunks_mut::<8>().0 {
            *entry = (u64::from_le_bytes(*entry) + memory as u64).to_le_bytes();
        }
        // SAFETY: the mapping has `size` bytes and can be written, and nobody else knows it.
        unsafe { memory.cast::<u8>().copy_from_nonoverlapping(bytes.as_ptr(), size) };
        // SAFETY: it is the mapping from above.
        let result = unsafe { libc::mprotect(memory, size, libc::PROT_READ | libc::PROT_EXEC) };
        (result == 0).then_some(program)
    }

    /// Runs the macro at instruction `start` with the parameters in `fifo`, for about `most` instructions: they are counted
    /// where it jumps.
    ///
    /// # Errors
    /// What it did that is not allowed or not known. It stops there, and what it wrote before stays.
    pub fn run<H: Host>(
        &self,
        most: u32,
        start: u32,
        fifo: &mut Vec<u32>,
        data: &mut [u32],
        host: &mut H,
    ) -> Result<(), Error> {
        self.run_inner(most, start, Call { host, initial: &[], fifo, using_fifo: true, data })
    }

    /// Runs the macro at instruction `start` reading directly from `params` without copying into
    /// `fifo` unless the macro appends parameters via `DMA_READ_FIFOED`.
    ///
    /// # Errors
    /// What it did that is not allowed or not known. It stops there, and what it wrote before stays.
    pub fn run_slice<H: Host>(
        &self,
        most: u32,
        start: u32,
        params: &[u32],
        fifo: &mut Vec<u32>,
        data: &mut [u32],
        host: &mut H,
    ) -> Result<(), Error> {
        fifo.clear();
        self.run_inner(most, start, Call { host, initial: params, fifo, using_fifo: false, data })
    }

    fn run_inner<H: Host>(
        &self,
        most: u32,
        start: u32,
        mut call: Call<'_, H>,
    ) -> Result<(), Error> {
        let mut state = State {
            regs: [0; 24],
            carry: 0,
            method: 0,
            increment: 0,
            loop_count: 0,
            loop_start: 0,
            loop_end: 0,
            next_pc: 0,
            steps: most,
            entered: start,
            start,
            consumed: 0,
            params_size: 0,
            end_next: 0,
            stopped: 0,
            cancel_end: 0,
            scratch_x: 0,
            scratch_y: 0,
            params: std::ptr::null(),
            data: std::ptr::null_mut(),
            data_size: 0,
            left_out: 0,
            user: std::ptr::null_mut(),
            emit: emit::<H>,
            read_reg: read_reg::<H>,
            values: std::ptr::null(),
            values_size: 0,
            fast_read: std::ptr::null(),
            fast_read_size: 0,
            unchanged_size: 0,
            unchanged: std::ptr::null(),
            shadow: std::ptr::null(),
        };
        let user = &raw mut call;
        state.user = user.cast();
        // SAFETY: `call` is a local that is only used through this pointer from here to the end of the code.
        unsafe { (*user).refresh(&mut state) };
        // SAFETY: the memory begins with a function of this type, see `Generator::generate`.
        let entry = unsafe { std::mem::transmute::<*mut libc::c_void, Entry>(self.memory) };
        let error = entry(&raw mut state);
        if state.left_out != 0 {
            call.host.left_out(state.left_out);
        }
        match error {
            0 => Ok(()),
            error => Err(Error::ALL[error as usize - 1]),
        }
    }
}

/// The state.
const RBX: Reg = 3;
const RSP: Reg = 4;
/// Arguments of a function, with RDX.
const RSI: Reg = 6;
const RDI: Reg = 7;
/// What an instruction took from the parameters, and the results of its operations.
const LOADS: [Reg; 2] = [12, 13];
const RESULTS: [Reg; 2] = [14, 15];

/// Conditions as x86 numbers them.
const BELOW: u8 = 2;
const NOT_BELOW: u8 = 3;
const EQUAL: u8 = 4;
const NOT_EQUAL: u8 = 5;
const NOT_ABOVE: u8 = 6;
const LESS: u8 = 12;
const NOT_GREATER: u8 = 14;

/// Generated code, with the address of each instruction seen from its start, from `table` on.
struct Code {
    bytes: Vec<u8>,
    table: usize,
}

/// A place in the code that jumps can go to before it is known.
#[derive(Clone, Copy)]
struct Label(usize);

struct Generator {
    asm: Assembler,
    count: u32,
    /// Where each label is, and the ends of the jumps to labels.
    labels: Vec<Option<usize>>,
    jumps: Vec<(usize, Label)>,
    dispatch: Label,
    success: Label,
    failures: [Label; Error::ALL.len()],
    /// Where a loop can end, and what can run right after an END. Only those check for it.
    loop_end: Vec<bool>,
    after_end: Vec<bool>,
}

/// A field of the state.
macro_rules! field {
    ($name:ident) => {
        Address { base: RBX, index: None, offset: offset_of!(State, $name) as i32 }
    };
}

const fn register(n: u32) -> Address {
    Address { base: RBX, index: None, offset: (offset_of!(State, regs) + n as usize * 4) as i32 }
}

/// A word, or a byte, of a table at `base`.
const fn entry(base: Reg, index: Reg, scale: u8) -> Address {
    Address { base, index: Some((index, scale)), offset: 0 }
}

const fn is_flow(op: u32) -> bool {
    matches!(op, 23..=29)
}

impl Generator {
    /// An [`Entry`], and what it jumps to.
    fn generate(code: &[Instruction]) -> Code {
        let count = code.len() as u32;
        // Those of the instructions are first.
        let mut labels = vec![None; code.len()];
        let mut label = || {
            labels.push(None);
            Label(labels.len() - 1)
        };
        let (dispatch, success, leave) = (label(), label(), label());
        let failures = std::array::from_fn(|_| label());
        let (loop_end, after_end) = analyze(code);
        let asm = Assembler { code: Vec::with_capacity(code.len() * 160) };
        let mut it = Self {
            asm,
            count,
            labels,
            jumps: Vec::new(),
            dispatch,
            success,
            failures,
            loop_end,
            after_end,
        };
        // PUSH RBX, RBP, R12 to R15, and SUB RSP, 8: calls need a stack of 16 bytes.
        it.asm.code.extend([0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
        it.asm.ri(true, 5, RSP, 8);
        it.asm.mov(true, RBX, RDI);
        it.load(RAX, field!(start));
        let mut tables = vec![it.go_to_eax()];
        for (pc, instruction) in code.iter().enumerate() {
            it.place(Label(pc));
            it.instruction(pc as u32, instruction);
        }

        // Goes on at EAX, after the instruction before ECX. Every way back comes through here.
        it.place(dispatch);
        it.asm.rm(0, false, 0x2b, RCX, field!(entered), false);
        it.store(field!(entered), RAX);
        it.asm.rm(0, false, 0x29, RCX, field!(steps), false);
        it.jump_if(NOT_ABOVE, it.failure(Error::StepLimit));
        tables.push(it.go_to_eax());

        it.place(success);
        it.zero(RAX);
        it.place(leave);
        it.asm.ri(true, 0, RSP, 8);
        it.asm.code.extend([0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5d, 0x5b, 0xc3]);
        for error in Error::ALL {
            it.place(it.failure(error));
            it.asm.number(RAX, error as u64);
            it.jump(leave);
        }

        let mut bytes = it.asm.code;
        for (from, label) in it.jumps {
            let to = it.labels[label.0].expect("each label has its place");
            bytes[from - 4..from].copy_from_slice(&(to as i32 - from as i32).to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(8), 0xcc);
        let table = bytes.len();
        for from in tables {
            bytes[from - 4..from].copy_from_slice(&(table as i32 - from as i32).to_le_bytes());
        }
        for at in &it.labels[..code.len()] {
            bytes.extend((at.expect("each instruction has code") as u64).to_le_bytes());
        }
        Code { bytes, table }
    }

    fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    fn place(&mut self, label: Label) {
        self.labels[label.0] = Some(self.asm.code.len());
    }

    fn failure(&self, error: Error) -> Label {
        self.failures[error as usize - 1]
    }

    fn jump(&mut self, to: Label) {
        self.asm.code.extend([0xe9, 0, 0, 0, 0]);
        self.jumps.push((self.asm.code.len(), to));
    }

    fn jump_if(&mut self, condition: u8, to: Label) {
        self.asm.code.extend([0x0f, 0x80 | condition, 0, 0, 0, 0]);
        self.jumps.push((self.asm.code.len(), to));
    }

    /// Goes to the instruction in EAX. Gives the end of the distance to the table.
    fn go_to_eax(&mut self) -> usize {
        let count = self.count as i32;
        self.asm.ri(false, 7, RAX, count);
        self.jump_if(NOT_BELOW, self.failure(Error::OutsideCode));
        self.asm.code.extend([0x48, 0x8d, 0x0d, 0, 0, 0, 0]); // LEA RCX, [RIP + distance]
        let from = self.asm.code.len();
        self.asm.rm(0, false, 0xff, 4, entry(RCX, RAX, 3), false); // JMP
        from
    }

    fn load(&mut self, to: Reg, from: Address) {
        self.asm.rm(0, false, 0x8b, to, from, false);
    }

    fn load_pointer(&mut self, to: Reg, from: Address) {
        self.asm.rm(0, true, 0x8b, to, from, false);
    }

    fn store(&mut self, to: Address, from: Reg) {
        self.asm.rm(0, false, 0x89, from, to, false);
    }

    fn store_number(&mut self, to: Address, value: u32) {
        self.asm.rm(0, false, 0xc7, 0, to, false);
        self.asm.code.extend(value.to_le_bytes());
    }

    fn store_byte(&mut self, to: Address, value: u8) {
        self.asm.rm(0, false, 0xc6, 0, to, false);
        self.asm.byte(value);
    }

    /// CMP of a register with memory.
    fn compare(&mut self, with: Reg, at: Address) {
        self.asm.rm(0, false, 0x3b, with, at, false);
    }

    fn compare_number(&mut self, at: Address, value: u32) {
        self.asm.rm(0, false, 0x81, 7, at, false);
        self.asm.code.extend(value.to_le_bytes());
    }

    fn compare_byte(&mut self, at: Address, value: u8) {
        self.asm.rm(0, false, 0x80, 7, at, false);
        self.asm.byte(value);
    }

    fn zero(&mut self, register: Reg) {
        self.asm.rr(false, 0x33, register, register);
    }

    fn test(&mut self, wide: bool, register: Reg) {
        self.asm.rr(wide, 0x85, register, register);
    }

    /// An operand of an operation. One that is not known was refused before.
    fn get(&mut self, to: Reg, it: &Instruction, from: u32, lane: usize) {
        let signed = |imm: u32| u64::from(imm as u16 as i16 as u32);
        match from {
            ..=23 => self.load(to, register(from)),
            25 => self.asm.number(to, signed(it.imm[lane])),
            26 => self.asm.number(to, signed(it.imm[1 - lane])),
            27 => self.asm.number(to, u64::from(it.imm[0] << 16 | it.imm[1])),
            28 | 29 => self.asm.mov(false, to, LOADS[from as usize - 28]),
            _ => self.zero(to),
        }
    }

    fn instruction(&mut self, pc: u32, it: &Instruction) {
        for (i, to) in (0..).zip(LOADS) {
            if it.loads(i) {
                self.load(RAX, field!(consumed));
                self.compare(RAX, field!(params_size));
                self.jump_if(NOT_BELOW, self.failure(Error::FifoUnderflow));
                self.load_pointer(RCX, field!(params));
                self.load(to, entry(RCX, RAX, 2));
                self.asm.ri(false, 0, RAX, 1);
                self.store(field!(consumed), RAX);
            }
        }
        if it.mode == 0 {
            return self.body(pc, it, 15);
        }
        if it.predicate >= 30 {
            return self.jump(self.failure(Error::InvalidSource));
        }
        let when_false = self.label();
        self.get(RAX, it, it.predicate, 0);
        self.test(false, RAX);
        self.jump_if(EQUAL, when_false);
        self.body(pc, it, it.mask(true));
        self.place(when_false);
        self.body(pc, it, it.mask(false));
    }

    /// The operations and outputs in `mask`, and the way to the next instruction.
    fn body(&mut self, pc: u32, it: &Instruction, mask: u32) {
        let is_active = |lane: usize| mask >> lane & 1 == 1;
        if (0..2).any(|lane| is_active(lane) && (it.a[lane] >= 30 || it.b[lane] >= 30)) {
            return self.jump(self.failure(Error::InvalidSource));
        }
        // The result of an operation that does not happen is 0 for an output.
        for lane in (0..2).filter(|&lane| !is_active(lane)) {
            let result = lane as u32 + 1;
            let is_taken = |out: usize| it.method[out] == result || it.emit[out] == result;
            if (0..2).any(|out| mask >> (2 + out) & 1 == 1 && is_taken(out)) {
                self.zero(RESULTS[lane]);
            }
        }
        let flow = (0..2).any(|lane| is_active(lane) && is_flow(it.op[lane]));
        if flow {
            self.store_number(field!(next_pc), pc + 1);
            self.store_byte(field!(cancel_end), 0);
        }
        // Both operations read the registers before the first one writes its own (or reads a
        // register via op 22, matching upstream `macro_turing_jit.h:429`).
        let is_early = is_active(0)
            && is_active(1)
            && ((it.to[0] < 24 && (it.to[0] == it.a[1] || it.to[0] == it.b[1])) || it.op[0] == 22);
        if is_early {
            self.get(RAX, it, it.a[1], 1);
            self.store(field!(scratch_x), RAX);
            self.get(RAX, it, it.b[1], 1);
            self.store(field!(scratch_y), RAX);
        }
        for lane in (0..2).filter(|&lane| is_active(lane)) {
            if lane == 1 && is_early {
                self.load(RCX, field!(scratch_x));
                self.load(RDX, field!(scratch_y));
            } else {
                self.get(RCX, it, it.a[lane], lane);
                self.get(RDX, it, it.b[lane], lane);
            }
            if !self.operation(pc, it, lane) {
                return;
            }
            self.asm.mov(false, RESULTS[lane], RAX);
            match it.to[lane] {
                to @ ..=23 => self.store(register(to), RAX),
                24 => {}
                _ => return self.jump(self.failure(Error::InvalidDestination)),
            }
        }
        for out in (0..2).filter(|out| mask >> (2 + out) & 1 == 1) {
            if it.method[out] != 0 {
                if !self.output(RAX, it, it.method[out]) {
                    return;
                }
                self.asm.mov(false, RCX, RAX);
                self.asm.ri(false, 4, RCX, 0xfff);
                self.store(field!(method), RCX);
                self.asm.shift(false, 5, RAX, 12);
                self.asm.ri(false, 4, RAX, 15);
                self.store(field!(increment), RAX);
            }
            if it.emit[out] != 0 {
                if !self.output(RDX, it, it.emit[out]) {
                    return;
                }
                self.emit();
            }
        }
        self.go_on(pc, it, flow);
    }

    /// Writes EDX to the method.
    fn emit(&mut self) {
        let [call, left_out, done] = std::array::from_fn(|_| self.label());
        self.load(RSI, field!(method));
        self.compare(RSI, field!(unchanged_size));
        self.jump_if(NOT_BELOW, call);
        self.load_pointer(RAX, field!(unchanged));
        self.compare_byte(entry(RAX, RSI, 0), 0);
        self.jump_if(EQUAL, call);
        self.load_pointer(RAX, field!(values));
        self.compare(RDX, entry(RAX, RSI, 2));
        self.jump_if(NOT_EQUAL, call);
        self.load_pointer(RAX, field!(shadow));
        self.test(true, RAX);
        self.jump_if(EQUAL, left_out);
        self.compare(RDX, entry(RAX, RSI, 2));
        self.jump_if(NOT_EQUAL, call);
        self.place(left_out);
        self.asm.rm(0, false, 0xff, 0, field!(left_out), false); // INC
        self.jump(done);
        self.place(call);
        self.asm.mov(true, RDI, RBX);
        self.asm.rm(0, false, 0xff, 2, field!(emit), false); // CALL
        self.asm.code.extend([0x84, 0xc0]); // TEST AL, AL
        self.jump_if(EQUAL, self.failure(Error::UnsupportedEmit));
        self.place(done);
        self.load(RAX, field!(increment));
        self.asm.rm(0, false, 0x01, RAX, field!(method), false);
    }

    /// The way from an instruction to the next one.
    fn go_on(&mut self, pc: u32, it: &Instruction, flow: bool) {
        if self.after_end[pc as usize] {
            self.compare_byte(field!(end_next), 0);
            self.jump_if(NOT_EQUAL, self.success);
        }
        if flow {
            self.compare_byte(field!(stopped), 0);
            self.jump_if(NOT_EQUAL, self.success);
        }
        if it.end && flow {
            self.asm.rm(0, false, 0x8a, RAX, field!(cancel_end), false);
            self.asm.code.extend([0x34, 1]); // XOR AL, 1
            self.asm.rm(0, false, 0x88, RAX, field!(end_next), false);
        } else if it.end {
            self.store_byte(field!(end_next), 1);
        }
        if self.loop_end[pc as usize] {
            let no_loop = self.label();
            self.compare_number(field!(loop_count), 0);
            self.jump_if(EQUAL, no_loop);
            self.compare_number(field!(loop_end), pc);
            self.jump_if(NOT_EQUAL, no_loop);
            self.asm.rm(0, false, 0xff, 1, field!(loop_count), false); // DEC
            self.load(RAX, field!(loop_start));
            self.asm.ri(false, 0, RAX, 1);
            self.dispatch(pc);
            self.place(no_loop);
        }
        let next = pc + 1;
        if flow {
            self.load(RAX, field!(next_pc));
            if next < self.count {
                self.asm.ri(false, 7, RAX, next as i32);
                self.jump_if(EQUAL, Label(next as usize));
            }
            self.dispatch(pc);
        } else if next < self.count {
            self.jump(Label(next as usize));
        } else {
            self.jump(self.failure(Error::OutsideCode));
        }
    }

    /// Goes from the instruction at `pc` to the one in EAX.
    fn dispatch(&mut self, pc: u32) {
        self.asm.number(RCX, u64::from(pc + 1));
        self.jump(self.dispatch);
    }

    /// `false` when it is not known, and the macro ends here.
    fn output(&mut self, to: Reg, it: &Instruction, from: u32) -> bool {
        let number = match from {
            1 | 2 => {
                self.asm.mov(false, to, RESULTS[from as usize - 1]);
                return true;
            }
            3 | 4 => {
                self.asm.mov(false, to, LOADS[from as usize - 3]);
                return true;
            }
            5 | 6 => it.imm[from as usize - 5],
            8 | 9 => it.imm[from as usize - 8] >> 12,
            10 => it.imm[0] << 16 | it.imm[1],
            _ => {
                self.jump(self.failure(Error::InvalidOutput));
                return false;
            }
        };
        self.asm.number(to, u64::from(number));
        true
    }

    /// Compares ECX with EDX as `op` says, and has 1 in EAX when that is true.
    fn holds(&mut self, op: u32) {
        self.asm.rr(false, 0x3b, RCX, RDX);
        let condition = match op {
            17 | 25 => LESS,
            18 | 26 => BELOW,
            19 | 27 => NOT_GREATER,
            20 | 28 => NOT_ABOVE,
            _ => EQUAL,
        };
        self.set(condition);
    }

    /// EAX is 1 when a condition is true, and 0 when it is not.
    fn set(&mut self, condition: u8) {
        self.asm.code.extend([0x0f, 0x90 | condition, 0xc0, 0x0f, 0xb6, 0xc0]); // SETcc AL, and MOVZX
    }

    /// Does the operation of a lane with ECX and EDX, and leaves the result in EAX. `false` when it always stops the macro.
    fn operation(&mut self, pc: u32, it: &Instruction, lane: usize) -> bool {
        let (op, imm) = (it.op[lane], it.imm[lane]);
        match op {
            // The carry is that of the host.
            0 | 2 => {
                self.asm.rr(false, if op == 0 { 0x03 } else { 0x2b }, RCX, RDX);
                self.set(BELOW);
                self.store(field!(carry), RAX);
                self.asm.mov(false, RAX, RCX);
            }
            1 => {
                self.asm.lea(false, RAX, entry(RCX, RDX, 0));
                self.asm.rm(0, false, 0x03, RAX, field!(carry), false);
            }
            3 => {
                self.asm.mov(false, RAX, RCX);
                self.asm.rr(false, 0x2b, RAX, RDX);
                self.asm.rm(0, false, 0x2b, RAX, field!(carry), false);
            }
            4 | 6 => {
                if op == 4 {
                    self.asm.rr(true, 0x63, RAX, RCX); // MOVSXD
                    self.asm.rr(true, 0x63, RDX, RDX);
                } else {
                    self.asm.mov(false, RAX, RCX);
                    self.asm.mov(false, RDX, RDX);
                }
                self.asm.rr(true, 0x0faf, RAX, RDX); // IMUL
                self.asm.mov(true, RCX, RAX);
                self.asm.shift(true, 5, RCX, 32);
                self.store(field!(carry), RCX);
            }
            5 => self.load(RAX, field!(carry)),
            // Waits for what was read into the parameters, which is there already.
            7 => {
                self.asm.ri(false, 7, RCX, 0x1000);
                self.jump_if(NOT_EQUAL, self.failure(Error::UnsupportedExtended));
                self.zero(RAX);
            }
            8 => {
                self.asm.opcode(0xf3, false, 0x0fbd, RAX, 0, RCX, false); // LZCNT
                self.asm.byte(0xc0 | RAX << 3 | RCX);
            }
            // SHLX, SHRX and SARX take the lowest five bits of the count.
            9 => self.asm.shift_by(false, 1, RAX, RCX, RDX),
            10 => self.asm.shift_by(false, 3, RAX, RCX, RDX),
            11 => self.asm.shift_by(false, 2, RAX, RCX, RDX),
            12..=15 => {
                self.asm.mov(false, RAX, RCX);
                self.asm.rr(false, [0x23, 0x23, 0x0b, 0x33][op as usize - 12], RAX, RDX);
                if op == 13 {
                    self.asm.code.extend([0xf7, 0xd0]); // NOT EAX
                }
            }
            16 => {
                let (to, count, from) = (imm >> 10 & 63, imm >> 5 & 31, imm & 31);
                if to >= 32 {
                    self.jump(self.failure(Error::InvalidMerge));
                    return false;
                }
                let bits = (1_u32 << count) - 1;
                self.asm.mov(false, RAX, RCX);
                self.asm.ri(false, 4, RAX, !(bits << to) as i32);
                self.asm.shift(false, 5, RDX, from);
                self.asm.ri(false, 4, RDX, bits as i32);
                self.asm.shift(false, 4, RDX, to);
                self.asm.rr(false, 0x0b, RAX, RDX);
            }
            17..=21 => {
                self.holds(op);
                self.asm.code.extend([0xf7, 0xd8]); // NEG EAX
            }
            22 => {
                let [direct, done] = std::array::from_fn(|_| self.label());
                self.asm.lea(false, RCX, entry(RCX, RDX, 0));
                self.asm.ri(false, 4, RCX, 0xffff);
                self.zero(RAX);
                self.compare(RCX, field!(values_size));
                self.jump_if(NOT_BELOW, done);
                self.compare(RCX, field!(fast_read_size));
                self.jump_if(NOT_BELOW, direct);
                self.load_pointer(RAX, field!(fast_read));
                self.compare_byte(entry(RAX, RCX, 0), 0);
                self.jump_if(NOT_EQUAL, direct);
                self.asm.mov(true, RDI, RBX);
                self.asm.mov(false, RSI, RCX);
                self.asm.rm(0, false, 0xff, 2, field!(read_reg), false); // CALL
                self.jump(done);
                self.place(direct);
                self.load_pointer(RAX, field!(values));
                self.load(RAX, entry(RAX, RCX, 2));
                self.place(done);
            }
            23 => {
                if imm < 2 {
                    self.jump(self.failure(Error::InvalidLoop));
                    return false;
                }
                let [skip, done] = std::array::from_fn(|_| self.label());
                self.compare_number(field!(loop_count), 0);
                self.jump_if(NOT_EQUAL, self.failure(Error::InvalidLoop));
                self.test(false, RCX);
                self.jump_if(EQUAL, skip);
                self.asm.ri(false, 5, RCX, 1);
                self.store(field!(loop_count), RCX);
                self.store_number(field!(loop_start), pc);
                self.store_number(field!(loop_end), pc + imm - 1);
                self.jump(done);
                self.place(skip);
                self.store_number(field!(next_pc), pc + imm);
                self.place(done);
                self.zero(RAX);
            }
            24 => {
                self.store_number(field!(next_pc), pc + (imm & 0x7fff));
                self.zero(RAX);
            }
            25..=29 => {
                let not_taken = self.label();
                self.holds(op);
                self.asm.ri(false, 7, RAX, (imm >> 15) as i32);
                self.jump_if(NOT_EQUAL, not_taken);
                if let Some(offset) = it.branch(lane) {
                    self.store_number(field!(next_pc), pc.wrapping_add_signed(offset));
                    self.store_byte(field!(cancel_end), (imm >> 14 & 1) as u8);
                } else {
                    self.store_byte(field!(stopped), 1);
                }
                self.place(not_taken);
                self.zero(RAX);
            }
            30 | 31 => {
                self.compare(RCX, field!(data_size));
                let is_read = op == 30;
                let error = if is_read {
                    Error::DataRamReadOutOfBounds
                } else {
                    Error::DataRamWriteOutOfBounds
                };
                self.jump_if(NOT_BELOW, self.failure(error));
                self.load_pointer(RAX, field!(data));
                if is_read {
                    self.load(RAX, entry(RAX, RCX, 2));
                } else {
                    self.store(entry(RAX, RCX, 2), RDX);
                    self.zero(RAX);
                }
            }
            _ => unreachable!("an operation has 5 bits"),
        }
        true
    }
}

/// Where a loop can end, and which instructions can run right after an END.
fn analyze(code: &[Instruction]) -> (Vec<bool>, Vec<bool>) {
    let mut loop_end = vec![false; code.len()];
    let mut after_end = vec![false; code.len()];
    let mark = |set: &mut Vec<bool>, pc: usize| {
        if let Some(is_in) = set.get_mut(pc) {
            *is_in = true;
        }
    };
    let loops = |it: &Instruction, lane: usize| it.op[lane] == 23 && it.imm[lane] >= 2;
    for (pc, it) in code.iter().enumerate() {
        for lane in 0..2 {
            let imm = it.imm[lane] as usize;
            if loops(it, lane) {
                let end = pc + imm - 1;
                mark(&mut loop_end, end);
                // An END at a loop's last instruction can be followed by the loop's second one.
                if code.get(end).is_some_and(|it| it.end) {
                    mark(&mut after_end, pc + 1);
                }
            }
            if it.end {
                match it.op[lane] {
                    23 => mark(&mut after_end, pc + imm),
                    24 => mark(&mut after_end, pc + (imm & 0x7fff)),
                    25..=29 => {
                        let to = it.branch(lane).and_then(|by| pc.checked_add_signed(by as isize));
                        to.into_iter().for_each(|to| mark(&mut after_end, to));
                    }
                    _ => {}
                }
            }
        }
        if it.end {
            mark(&mut after_end, pc + 1);
        }
    }
    (loop_end, after_end)
}
