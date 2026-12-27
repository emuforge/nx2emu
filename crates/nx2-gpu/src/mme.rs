//! The macro engine of Turing and later: small programs that turn a few parameters into many methods.
//!
//! An instruction has 96 bits: two operations on 24 registers, and two outputs. What they do is from Mesa's simulator
//! (`mme_tu104_sim.c`, MIT), as the upstream reference has it (`macro_turing.h`). [`nx2_jit::macros`] takes them apart and compiles them;
//! this is the interpreter, for hosts that nothing is compiled for, and for tests. As in compiled code, a register that a
//! macro did not write is 0.

use nx2_jit::macros::Instruction;
pub use nx2_jit::macros::{Error, Host, Registers};

/// Words of macro code that fit in its memory.
pub const CODE_WORDS: usize = 0x8000;
/// Words of the memory that macros keep values in.
pub const DATA_WORDS: usize = 0xc00;

/// The code of macros. Each instruction is taken apart once, when it runs first.
#[derive(Default)]
pub struct Code {
    words: Vec<u32>,
    steps: Vec<Step>,
    /// Of the last call.
    pub(crate) effects: Effects,
}

impl Code {
    /// Room for `count` words, which are 0.
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self {
            words: vec![0; count],
            steps: vec![Step::default(); count / 3],
            effects: Effects::default(),
        }
    }

    /// The instructions, for [`nx2_jit::macros::Program::new`].
    pub(crate) fn instructions(&self) -> Vec<Instruction> {
        self.words.as_chunks::<3>().0.iter().map(|words| Instruction::new(*words)).collect()
    }

    pub(crate) fn words(&self) -> &[u32] {
        &self.words
    }

    /// Changes a word. `false` when there is no such word.
    pub fn set(&mut self, at: usize, value: u32) -> bool {
        let Some(word) = self.words.get_mut(at) else { return false };
        *word = value;
        if let Some(step) = self.steps.get_mut(at / 3) {
            step.is_ready = false;
        }
        true
    }
}

/// Numbers that an instruction can use, by their place: the 24 registers, 0, what comes from its immediates, two parameters
/// and its two results.
type Numbers = [u32; 64];
const ZERO: u8 = 24;
/// The two immediates with their signs, both as one number, both without signs, and their upper 4 bits.
const SIGNED: u8 = 25;
const BOTH: u8 = 27;
const PLAIN: u8 = 28;
const UPPER: u8 = 30;
const LOADED: u8 = 32;
const RESULT: u8 = 34;
/// Where a result goes that no register takes.
const NOWHERE: u8 = 36;

/// An instruction that was taken apart.
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Step {
    /// What goes to the places from [`ZERO`] on.
    fixed: [u32; 8],
    /// What happens when the predicate is zero, and when it is not: a bit for each operation, each output, and each operation
    /// that only sets the carry to 0.
    parts: [u8; 2],
    predicate: u8,
    op: [u8; 2],
    to: [u8; 2],
    a: [u8; 2],
    b: [u8; 2],
    /// Places of what the outputs take, or 0 for nothing.
    method: [u8; 2],
    emit: [u8; 2],
    /// Which parameters it takes, a bit each.
    loads: u8,
    end: bool,
    is_ready: bool,
    /// It has a field that is not known. [`Machine::slowly`] says whether that matters.
    is_odd: bool,
}

impl Step {
    fn new(words: [u32; 3]) -> Self {
        let it = Instruction::new(words);
        let [low, high] = it.imm;
        let mut is_odd = false;
        let mut place = |from: u32, lane: u8| match from {
            0..24 => from as u8,
            24 => ZERO,
            25 => SIGNED + lane,
            26 => SIGNED + 1 - lane,
            27 => BOTH,
            28 | 29 => LOADED + from as u8 - 28,
            _ => {
                is_odd = true;
                ZERO
            }
        };
        let predicate = if it.mode == 0 { ZERO } else { place(it.predicate, 0) };
        let a = [place(it.a[0], 0), place(it.a[1], 1)];
        let b = [place(it.b[0], 0), place(it.b[1], 1)];
        let mut output = |from: u32| match from {
            0 => 0,
            1 | 2 => RESULT + from as u8 - 1,
            3 | 4 => LOADED + from as u8 - 3,
            5 | 6 => PLAIN + from as u8 - 5,
            8 | 9 => UPPER + from as u8 - 8,
            10 => BOTH,
            _ => {
                is_odd = true;
                0
            }
        };
        let (method, emit) = (it.method.map(&mut output), it.emit.map(&mut output));
        is_odd |= it.to.iter().any(|&to| to > 24);
        let parts = [false, true].map(|predicate| {
            let mut mask = if it.mode == 0 { 15 } else { it.mask(predicate) };
            for lane in 0..2 {
                // A sum of nothing that goes nowhere.
                let is_idle = it.op[lane] == 0 && (a[lane], b[lane]) == (ZERO, ZERO);
                if is_idle && it.to[lane] == 24 && mask >> lane & 1 == 1 {
                    mask = mask & !(1 << lane) | 16 << lane;
                }
                if (method[lane], emit[lane]) == (0, 0) {
                    mask &= !(4 << lane);
                }
            }
            mask as u8
        });
        let signed = |imm: u32| imm as u16 as i16 as u32;
        Self {
            fixed: [
                0,
                signed(low),
                signed(high),
                low << 16 | high,
                low,
                high,
                low >> 12,
                high >> 12,
            ],
            parts,
            predicate,
            op: it.op.map(|op| op as u8),
            to: it.to.map(|to| if to < 24 { to as u8 } else { NOWHERE }),
            a,
            b,
            method,
            emit,
            loads: u8::from(it.loads(0)) | u8::from(it.loads(1)) << 1,
            end: it.end,
            is_ready: true,
            is_odd,
        }
    }
}

/// What a call took from elsewhere than its parameters, and what it changed of the macros' memory: addresses and values in
/// their order.
#[derive(Default)]
pub(crate) struct Effects {
    pub reads_registers: bool,
    /// It read a word that it had written itself.
    pub rereads_data: bool,
    pub data_reads: Vec<[u32; 2]>,
    pub data_writes: Vec<[u32; 2]>,
}

impl Effects {
    fn clear(&mut self) {
        (self.reads_registers, self.rereads_data) = (false, false);
        self.data_reads.clear();
        self.data_writes.clear();
    }

    fn data_read(&mut self, at: u32, value: u32) {
        self.rereads_data |= self.data_writes.iter().any(|write| write[0] == at);
        self.data_reads.push([at, value]);
    }
}

/// Where a macro is.
struct Machine<'a> {
    effects: &'a mut Effects,
    numbers: Numbers,
    carry: u32,
    /// The method of the next output, and by how much it goes up.
    method: u32,
    step: u32,
    pc: u32,
    next: u32,
    /// Parameters that were taken.
    taken: usize,
    /// Instructions of a loop, and how often it goes round again.
    again: u32,
    first: u32,
    last: u32,
    /// The instruction after the one with the end still runs.
    ending: bool,
    stays: bool,
    stops: bool,
}

/// Runs the macro at instruction `start` with the parameters in `fifo`, for up to `most` instructions.
///
/// # Errors
/// What it did that is not allowed or not known. It stops there, and what it wrote before stays.
pub fn run(
    most: u32,
    code: &mut Code,
    start: u32,
    fifo: &mut Vec<u32>,
    data: &mut [u32],
    host: &mut impl Host,
) -> Result<(), Error> {
    let Code { words, steps, effects } = code;
    let mut machine = Machine::new(start, effects);
    for _ in 0..most {
        let at = machine.pc as usize;
        let step = steps.get_mut(at).ok_or(Error::OutsideCode)?;
        let words = || [words[at * 3], words[at * 3 + 1], words[at * 3 + 2]];
        if !step.is_ready {
            *step = Step::new(words());
        }
        let is_done = if machine.can(step, fifo) {
            machine.quickly(step, fifo, data, host)?
        } else {
            machine.slowly(&Instruction::new(words()), fifo, data, host)?
        };
        if is_done {
            return Ok(());
        }
    }
    Err(Error::StepLimit)
}

impl<'a> Machine<'a> {
    fn new(start: u32, effects: &'a mut Effects) -> Self {
        effects.clear();
        Self {
            effects,
            numbers: [0; 64],
            carry: 0,
            method: 0,
            step: 0,
            pc: start,
            next: 0,
            taken: 0,
            again: 0,
            first: 0,
            last: 0,
            ending: false,
            stays: false,
            stops: false,
        }
    }

    /// Whether nothing about an instruction needs a closer look: it is known, and its parameters are there.
    fn can(&self, it: &Step, fifo: &[u32]) -> bool {
        let taken = self.taken + it.loads.count_ones() as usize;
        !it.is_odd && taken <= fifo.len()
    }

    /// Runs an instruction that [`Machine::can`] is true for. Whether it was the last.
    #[inline(always)]
    fn quickly(
        &mut self,
        it: &Step,
        fifo: &mut Vec<u32>,
        data: &mut [u32],
        host: &mut impl Host,
    ) -> Result<bool, Error> {
        self.numbers[usize::from(ZERO)..][..8].copy_from_slice(&it.fixed);
        if it.loads != 0 {
            for i in 0..2 {
                if it.loads >> i & 1 == 1 {
                    self.numbers[usize::from(LOADED) + i] = fifo[self.taken];
                    self.taken += 1;
                }
            }
        }
        let get = |numbers: &Numbers, from: u8| numbers[usize::from(from) & 63];
        let parts = it.parts[usize::from(get(&self.numbers, it.predicate) != 0)];
        // Both operations read the registers before either writes one.
        let x = it.a.map(|from| get(&self.numbers, from));
        let y = it.b.map(|from| get(&self.numbers, from));
        self.begin();
        self.numbers[usize::from(RESULT)..][..2].fill(0);
        for lane in 0..2 {
            if parts >> lane & 1 == 1 {
                let imm = it.fixed[usize::from(PLAIN - ZERO) + lane];
                let value = self.operate(it.op[lane], [x[lane], y[lane], imm], data, host)?;
                self.numbers[usize::from(RESULT) + lane] = value;
                self.numbers[usize::from(it.to[lane]) & 63] = value;
            } else if parts >> lane & 16 != 0 {
                self.carry = 0;
            }
        }
        for lane in 0..2 {
            if parts >> lane & 4 != 0 {
                if it.method[lane] != 0 {
                    self.aim(get(&self.numbers, it.method[lane]));
                }
                if it.emit[lane] != 0 {
                    self.emit(get(&self.numbers, it.emit[lane]), fifo, data, host)?;
                }
            }
        }
        Ok(self.goes_on(it.end))
    }

    /// The same for any instruction, one field after the other. It says what is wrong with one.
    #[cold]
    fn slowly(
        &mut self,
        it: &Instruction,
        fifo: &mut Vec<u32>,
        data: &mut [u32],
        host: &mut impl Host,
    ) -> Result<bool, Error> {
        let mut load = [0; 2];
        for i in 0..2 {
            if it.loads(i) {
                load[i as usize] = *fifo.get(self.taken).ok_or(Error::FifoUnderflow)?;
                self.taken += 1;
            }
        }
        // Both operations read the registers before either writes one.
        let get = |machine: &Self, from: u32, lane: usize| match from {
            0..24 => Ok(machine.numbers[from as usize]),
            24 => Ok(0),
            25 => Ok(it.imm[lane] as u16 as i16 as u32),
            26 => Ok(it.imm[1 - lane] as u16 as i16 as u32),
            27 => Ok(it.imm[0] << 16 | it.imm[1]),
            28 | 29 => Ok(load[from as usize - 28]),
            _ => Err(Error::InvalidSource),
        };
        let mask = if it.mode == 0 { 15 } else { it.mask(get(self, it.predicate, 0)? != 0) };
        let mut operands = [(0, 0); 2];
        for lane in 0..2 {
            if mask >> lane & 1 == 1 {
                operands[lane] = (get(self, it.a[lane], lane)?, get(self, it.b[lane], lane)?);
            }
        }
        self.begin();
        let mut results = [0; 2];
        for lane in 0..2 {
            if mask >> lane & 1 == 0 {
                continue;
            }
            let (x, y) = operands[lane];
            let value = self.operate(it.op[lane] as u8, [x, y, it.imm[lane]], data, host)?;
            results[lane] = value;
            match it.to[lane] {
                to @ 0..24 => self.numbers[to as usize] = value,
                24 => {}
                _ => return Err(Error::InvalidDestination),
            }
        }
        let output = |from: u32| {
            Ok(match from {
                1 | 2 => results[from as usize - 1],
                3 | 4 => load[from as usize - 3],
                5 | 6 => it.imm[from as usize - 5],
                8 | 9 => it.imm[from as usize - 8] >> 12,
                10 => it.imm[0] << 16 | it.imm[1],
                _ => return Err(Error::InvalidOutput),
            })
        };
        for lane in 0..2 {
            if mask >> (2 + lane) & 1 == 0 {
                continue;
            }
            if it.method[lane] != 0 {
                self.aim(output(it.method[lane])?);
            }
            if it.emit[lane] != 0 {
                self.emit(output(it.emit[lane])?, fifo, data, host)?;
            }
        }
        Ok(self.goes_on(it.end))
    }

    /// Before the operations of an instruction.
    fn begin(&mut self) {
        self.next = self.pc + 1;
        (self.stays, self.stops) = (false, false);
    }

    /// One operation: the result of `x` and `y`, with its immediate.
    #[inline(always)]
    fn operate(
        &mut self,
        op: u8,
        [x, y, imm]: [u32; 3],
        data: &mut [u32],
        host: &mut impl Host,
    ) -> Result<u32, Error> {
        let holds = |op: u8| match op {
            17 | 25 => (x as i32) < y as i32,
            18 | 26 => x < y,
            19 | 27 => x as i32 <= y as i32,
            20 | 28 => x <= y,
            _ => x == y,
        };
        Ok(match op {
            0 => {
                let (sum, over) = x.overflowing_add(y);
                self.carry = u32::from(over);
                sum
            }
            1 => x.wrapping_add(y).wrapping_add(self.carry),
            2 => {
                let (rest, under) = x.overflowing_sub(y);
                self.carry = u32::from(under);
                rest
            }
            3 => x.wrapping_sub(y).wrapping_sub(self.carry),
            op @ (4 | 6) => {
                let product = match op {
                    4 => (i64::from(x as i32) * i64::from(y as i32)) as u64,
                    _ => u64::from(x) * u64::from(y),
                };
                self.carry = (product >> 32) as u32;
                product as u32
            }
            5 => self.carry,
            // Waits for what was read into the parameters, which is there already.
            7 if x == 0x1000 => 0,
            7 => return Err(Error::UnsupportedExtended),
            8 => x.leading_zeros(),
            9 => x << (y & 31),
            10 => x >> (y & 31),
            11 => (x as i32 >> (y & 31)) as u32,
            12 => x & y,
            13 => !(x & y),
            14 => x | y,
            15 => x ^ y,
            16 => {
                let (to, count, from) = (imm >> 10 & 63, imm >> 5 & 31, imm & 31);
                if to >= 32 {
                    return Err(Error::InvalidMerge);
                }
                let bits = (1 << count) - 1;
                x & !(bits << to) | (y >> from & bits) << to
            }
            op @ 17..=21 => 0_u32.wrapping_sub(u32::from(holds(op))),
            22 => {
                self.effects.reads_registers = true;
                let addr = x.wrapping_add(y) & 0xffff;
                let regs = host.registers();
                let is_fast = regs
                    .fast_read
                    .and_then(|mask| mask.get(addr as usize))
                    .is_none_or(|&ok| ok != 0);
                if is_fast { regs.get(addr) } else { host.read_register(addr) }
            }
            23 if self.again != 0 || imm < 2 => return Err(Error::InvalidLoop),
            23 => {
                if x == 0 {
                    self.next = self.pc + imm;
                } else {
                    (self.again, self.first, self.last) = (x - 1, self.pc + 1, self.pc + imm - 1);
                }
                0
            }
            24 => {
                self.next = self.pc + (imm & 0x7fff);
                0
            }
            op @ 25..=29 => {
                if holds(op) == (imm >> 15 == 1) {
                    // 13 bits with a sign. The lowest value ends the macro.
                    let offset = ((imm << 19) as i32) >> 19;
                    if offset == -4096 {
                        self.stops = true;
                    } else {
                        self.next = self.pc.wrapping_add_signed(offset);
                        self.stays = imm >> 14 & 1 == 1;
                    }
                }
                0
            }
            30 => {
                let value = *data.get(x as usize).ok_or(Error::DataRamReadOutOfBounds)?;
                self.effects.data_read(x, value);
                value
            }
            31 => {
                *data.get_mut(x as usize).ok_or(Error::DataRamWriteOutOfBounds)? = y;
                self.effects.data_writes.push([x, y]);
                0
            }
            _ => unreachable!("an operation has 5 bits"),
        })
    }

    /// Sets the method that outputs go to.
    fn aim(&mut self, to: u32) {
        (self.method, self.step) = (to & 0xfff, to >> 12 & 15);
    }

    fn emit(
        &mut self,
        value: u32,
        fifo: &mut Vec<u32>,
        data: &mut [u32],
        host: &mut impl Host,
    ) -> Result<(), Error> {
        if !host.write(self.method, value, fifo, data) {
            return Err(Error::UnsupportedEmit);
        }
        self.method += self.step;
        Ok(())
    }

    /// Goes to the next instruction. Whether there is none.
    fn goes_on(&mut self, end: bool) -> bool {
        if self.ending || self.stops {
            return true;
        }
        self.ending = end && !self.stays;
        if self.again > 0 && self.pc == self.last {
            self.again -= 1;
            self.next = self.first;
        }
        self.pc = self.next;
        false
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use nx2_jit::macros::{Program, Unchanged};

    use super::*;
    use crate::macro_memo::Memo;
    use crate::split::tagged_run;

    /// The fields of an instruction that a test needs. Registers default to 24, the zero register.
    #[derive(Clone, Copy)]
    pub struct Make {
        pub end: bool,
        pub mode: u32,
        pub predicate: u32,
        /// Operation, destination, first and second source, immediate.
        pub lanes: [(u32, u32, u32, u32, u32); 2],
        /// Method and value of each output.
        pub out: [(u32, u32); 2],
    }

    pub const IDLE: Make = Make {
        end: false,
        mode: 0,
        predicate: 24,
        lanes: [(0, 24, 24, 24, 0); 2],
        out: [(0, 0); 2],
    };

    impl Make {
        pub fn words(self) -> [u32; 3] {
            let mut bits = u128::from(self.end);
            let mut put = |low: u32, value: u32| bits |= u128::from(value) << low;
            put(1, self.mode);
            put(5, self.predicate);
            for (lane, base) in [(0, 10), (1, 46)] {
                let (op, to, a, b, imm) = self.lanes[lane];
                put(base, op);
                put(base + 5, to);
                put(base + 10, a);
                put(base + 15, b);
                put(base + 20, imm);
                let (method, emit) = self.out[lane];
                put(82 + 7 * lane as u32, method);
                put(85 + 7 * lane as u32, emit);
            }
            [(bits >> 64) as u32, (bits >> 32) as u32, bits as u32]
        }
    }

    /// Registers and what was written. Of the methods, only 0x157 to 0x15c do something.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Log {
        pub writes: Vec<(u32, u32)>,
        /// How many others there were, which changed nothing.
        pub unchanged: u32,
        registers: Vec<u32>,
        /// See [`Unchanged`].
        methods: Vec<u8>,
        shadow: Option<Vec<u32>>,
    }

    impl Default for Log {
        fn default() -> Self {
            Self {
                writes: Vec::new(),
                unchanged: 0,
                registers: (0..0xe00).map(|method| method * 10).collect(),
                methods: vec![0; 0xe00],
                shadow: None,
            }
        }
    }

    impl Host for Log {
        fn registers(&self) -> Registers<'_> {
            let shadow = self.shadow.as_deref();
            let unchanged = Some(Unchanged { methods: &self.methods, shadow });
            Registers { values: &self.registers, fast_read: None, unchanged }
        }

        fn left_out(&mut self, count: u32) {
            self.unchanged += count;
        }

        fn write(
            &mut self,
            method: u32,
            value: u32,
            fifo: &mut Vec<u32>,
            data: &mut [u32],
        ) -> bool {
            let at = method as usize;
            if at >= self.registers.len() {
                return false;
            }
            let is_same = self.shadow.as_ref().is_none_or(|shadow| shadow[at] == value);
            if self.methods[at] != 0 && self.registers[at] == value && is_same {
                self.unchanged += 1;
                return true;
            }
            self.writes.push((method, value));
            self.registers[at] = value;
            if let Some(shadow) = &mut self.shadow {
                shadow[at] = value;
            }
            let place = data.len().min(4);
            match method {
                0x157 => data[..place].fill(value),
                // The parameters move to another place.
                0x158 => {
                    fifo.reserve_exact(fifo.capacity() + 1);
                    fifo.push(0xabc);
                }
                0x159 => self.writes.extend(data[..place].iter().map(|word| (0x159, *word))),
                0x15c if place != 0 => data[place - 1] = value,
                _ => {}
            }
            true
        }
    }

    type Ran = (Result<(), Error>, Log, Vec<u32>, Vec<u32>);

    /// Runs a macro in the interpreter. Gives what it wrote, the parameters and the data after it.
    fn interpret(
        most: u32,
        code: &mut Code,
        start: u32,
        fifo: &[u32],
        data: &[u32],
        log: &Log,
    ) -> Ran {
        let (mut log, mut fifo, mut data) = (log.clone(), fifo.to_vec(), data.to_vec());
        let result = run(most, code, start, &mut fifo, &mut data, &mut log);
        (result, log, fifo, data)
    }

    /// The same for its compiled code.
    fn compiled(
        most: u32,
        code: &Program,
        start: u32,
        fifo: &[u32],
        data: &[u32],
        log: &Log,
    ) -> Ran {
        let (mut log, mut fifo, mut data) = (log.clone(), fifo.to_vec(), data.to_vec());
        let result = code.run(most, start, &mut fifo, &mut data, &mut log);
        (result, log, fifo, data)
    }

    fn load(instructions: impl Iterator<Item = [u32; 3]>) -> Code {
        let words: Vec<u32> = instructions.flatten().collect();
        let mut code = Code::new(words.len());
        words.iter().enumerate().for_each(|(at, word)| assert!(code.set(at, *word)));
        code
    }

    /// Runs a macro in all ways. They have to agree.
    fn call(code: &[Make], fifo: &[u32]) -> (Result<(), Error>, Vec<(u32, u32)>) {
        let mut code = load(code.iter().map(|it| it.words()));
        let (data, log) = ([0; 16], Log::default());
        let ran = interpret(100_000, &mut code, 0, fifo, &data, &log);
        if let Some(program) = Program::new(&code.instructions()) {
            assert_eq!(compiled(100_000, &program, 0, fifo, &data, &log), ran);
        }
        (ran.0, ran.1.writes)
    }

    #[test]
    fn parameters_go_out_as_methods_that_count_up() {
        // Method 0x100 with step 1 from the immediate, then two parameters.
        let send = Make {
            end: true,
            lanes: [(0, 24, 24, 24, 0x1100), (0, 24, 24, 24, 0)],
            out: [(5, 3), (0, 4)],
            ..IDLE
        };
        assert_eq!(call(&[send, IDLE], &[7, 8]), (Ok(()), vec![(0x100, 7), (0x101, 8)]));
        assert_eq!(call(&[send, IDLE], &[7]).0, Err(Error::FifoUnderflow));
    }

    #[test]
    fn a_loop_goes_round_as_often_as_it_says_and_not_at_all_for_zero() {
        let repeat = Make { lanes: [(23, 24, 28, 24, 2), IDLE.lanes[1]], ..IDLE };
        let body =
            Make { lanes: [(0, 24, 24, 24, 0x0200), IDLE.lanes[1]], out: [(5, 5), (0, 0)], ..IDLE };
        let end = Make { end: true, ..IDLE };
        for count in 0..4 {
            let (result, log) = call(&[repeat, body, end, IDLE], &[count]);
            assert_eq!((result, log.len()), (Ok(()), count as usize));
        }
    }

    #[test]
    fn carry_goes_from_one_operation_to_the_other() {
        // The lower and the upper half of a sum of 64 bits: 0xffffffff + 1.
        let add = Make {
            end: true,
            lanes: [(0, 0, 28, 25, 1), (1, 1, 24, 24, 0x300)],
            out: [(6, 1), (0, 2)],
            ..IDLE
        };
        assert_eq!(call(&[add, IDLE], &[u32::MAX]).1, [(0x300, 0), (0x300, 1)]);
    }

    #[test]
    fn a_predicate_picks_operations_and_outputs() {
        // UUTF: the first output when it is zero, the second when it is not.
        let pick = Make {
            end: true,
            mode: 9,
            predicate: 28,
            lanes: [(0, 24, 24, 24, 0x10), (0, 24, 24, 24, 0x20)],
            out: [(5, 5), (6, 6)],
        };
        assert_eq!(call(&[pick, IDLE], &[0]).1, [(0x10, 0x10)]);
        assert_eq!(call(&[pick, IDLE], &[1]).1, [(0x20, 0x20)]);
    }

    #[test]
    fn a_read_of_memory_can_add_parameters() {
        let ask =
            Make { lanes: [(0, 24, 24, 24, 0x158), IDLE.lanes[1]], out: [(5, 5), (0, 0)], ..IDLE };
        let send = Make {
            end: true,
            lanes: [(22, 24, 25, 24, 0x44), IDLE.lanes[1]],
            out: [(5, 3), (0, 1)],
            ..IDLE
        };
        assert_eq!(
            call(&[ask, send, IDLE], &[]).1,
            [(0x158, 0x158), (0x44, 0xabc), (0x44, 0x44 * 10)]
        );
    }

    #[test]
    fn what_is_not_allowed_is_an_error() {
        assert_eq!(call(&[IDLE], &[]).0, Err(Error::OutsideCode));
        let read = Make { lanes: [(0, 24, 30, 24, 0), IDLE.lanes[1]], ..IDLE };
        assert_eq!(call(&[read], &[]).0, Err(Error::InvalidSource));
        let forever = Make { lanes: [(24, 24, 24, 24, 0), IDLE.lanes[1]], ..IDLE };
        assert_eq!(call(&[forever], &[]).0, Err(Error::StepLimit));
    }

    struct Random(u64);
    impl Random {
        fn next(&mut self, below: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 20) as u32 % below
        }

        /// Mostly what a macro can do, and sometimes what it cannot.
        fn instruction(&mut self) -> [u32; 3] {
            if self.next(100) == 0 {
                return [self.next(u32::MAX), self.next(u32::MAX), self.next(u32::MAX)];
            }
            let mode = if self.next(3) == 0 { self.next(16) } else { 0 };
            let predicate = [24, 28, self.next(4), self.next(4)][self.next(4) as usize];
            let lanes = std::array::from_fn(|_| {
                let op = [0, 0, 16, 30, 31, self.next(32)][self.next(6) as usize];
                let to = [24, self.next(4), self.next(4), self.next(24)][self.next(4) as usize];
                let mut from = || {
                    [24, 25, 24 + self.next(6), self.next(4), self.next(4)][self.next(5) as usize]
                };
                let (a, b, known) = (from(), from(), [24, 25, self.next(4)][self.next(3) as usize]);
                let (a, b) = match op {
                    // Mostly a place in the data, and what is known.
                    30 | 31 => (known, b),
                    7 => (25, 24),
                    _ => (a, b),
                };
                let imm = match op {
                    7 => 0x1000,
                    16 => self.next(0x8000),
                    23 => 2 + self.next(5),
                    24 => self.next(8),
                    // Up to four instructions back or on, or to the end of the macro.
                    25..=29 if self.next(6) == 0 => self.next(8) << 13 | 0x1000,
                    25..=29 => self.next(8) << 13 | self.next(9).wrapping_sub(4) & 0x1fff,
                    _ => [self.next(16), self.next(0x1000)][self.next(2) as usize],
                };
                (op, to, a, b, imm)
            });
            let out = std::array::from_fn(|_| {
                let method = [0, 5, 6, self.next(7)][self.next(4) as usize];
                (method, [0, 0, 1 + self.next(6), 8 + self.next(3)][self.next(4) as usize])
            });
            Make { end: self.next(6) == 0, mode, predicate, lanes, out }.words()
        }
    }

    /// Runs a macro with [`Machine::slowly`] only.
    fn slowly(
        most: u32,
        words: &[[u32; 3]],
        start: u32,
        fifo: &[u32],
        data: &[u32],
        log: &Log,
    ) -> Ran {
        let (mut log, mut fifo, mut data) = (log.clone(), fifo.to_vec(), data.to_vec());
        let mut effects = Effects::default();
        let mut machine = Machine::new(start, &mut effects);
        let mut result = Err(Error::StepLimit);
        for _ in 0..most {
            let Some(&words) = words.get(machine.pc as usize) else {
                result = Err(Error::OutsideCode);
                break;
            };
            let it = Instruction::new(words);
            match machine.slowly(&it, &mut fifo, &mut data, &mut log) {
                Ok(false) => continue,
                Ok(true) => result = Ok(()),
                Err(why) => result = Err(why),
            }
            break;
        }
        (result, log, fifo, data)
    }

    #[test]
    fn interpreter_compiled_code_and_memo_do_the_same() {
        const MOST: u32 = 200;
        let mut random = Random(0x1234_5678_9abc_def1);
        let (mut ends, mut memo, mut left_out) = ([0; 3], Memo::default(), 0);
        for round in 0..20_000 {
            let count = 2 + random.next(12);
            let mut words: Vec<_> = (0..count).map(|_| random.instruction()).collect();
            let first = Make { lanes: [(0, 0, 28, 25, 3), (0, 1, 25, 24, random.next(9))], ..IDLE };
            let second = Make { lanes: [(0, 2, 28, 24, 0), (0, 3, 25, 24, 0x1234)], ..IDLE };
            words.splice(0..0, [first.words(), second.words()]);
            let start = if random.next(8) == 0 { random.next(count + 4) } else { 0 };
            let fifo: Vec<u32> = (0..8 + random.next(40)).map(|_| random.next(16)).collect();
            let mut log = Log::default();
            log.registers.iter_mut().for_each(|value| *value = random.next(9));
            log.methods.iter_mut().for_each(|is_plain| *is_plain = random.next(2) as u8);
            log.methods[0x157..=0x15c].fill(0);
            if random.next(2) == 0 {
                log.shadow =
                    Some(log.registers.iter().map(|value| value ^ random.next(2)).collect());
            }
            let mut code = load(words.iter().copied());
            let program = Program::new(&code.instructions());
            let mut data = [7; 16];
            // The second time, all of it was taken apart and is in the memo. Then the memo may not hold any more.
            for time in 0..3 {
                if time == 2 {
                    data[random.next(16) as usize] = random.next(9);
                }
                let slow = slowly(MOST, &words, start, &fifo, &data, &log);
                let ran = interpret(MOST, &mut code, start, &fifo, &data, &log);
                assert_eq!(ran, slow, "{words:x?}");
                if let Some(program) = &program {
                    let ran = compiled(MOST, program, start, &fifo, &data, &log);
                    if slow.0 == Err(Error::StepLimit) {
                        // Compiled code looks at the limit where it jumps.
                        assert!(ran.1.writes.starts_with(&slow.1.writes), "{words:x?}");
                    } else {
                        assert_eq!(ran, slow, "{words:x?}");
                    }
                }
                let (mut kept_log, mut kept_fifo, mut kept) = (log.clone(), fifo.clone(), data);
                let result = memo.run(
                    MOST,
                    round,
                    &mut code,
                    start,
                    &mut kept_fifo,
                    &mut kept,
                    &mut kept_log,
                );
                assert_eq!(
                    (result, &kept_log, &kept[..]),
                    (slow.0, &slow.1, &slow.3[..]),
                    "{words:x?}"
                );
                let has_written = !slow.1.writes.is_empty();
                ends[if slow.0.is_ok() { usize::from(has_written) } else { 2 }] += 1;
                left_out += slow.1.unchanged;
            }
        }
        // Many wrote something and came to their end, and many were stopped.
        assert!(ends[1] > 5000 && ends[2] > 5000 && left_out > 1000, "{ends:?} {left_out}");
    }

    #[test]
    fn a_tagged_run_does_the_same_whatever_the_tagged_words_are() {
        const TAG: u32 = 0xf1a9_0000;
        let mut random = Random(0x9876_5432_1abc_def1);
        let (mut followed, mut moved) = (0, 0);
        for _ in 0..20_000 {
            let mut words: Vec<_> =
                (0..2 + random.next(10)).map(|_| random.instruction()).collect();
            let first = Make { lanes: [(0, 0, 28, 24, 0), (0, 1, 25, 24, random.next(9))], ..IDLE };
            let second = Make { lanes: [(0, 2, 28, 24, 0), (0, 3, 25, 24, 0x1234)], ..IDLE };
            words.splice(0..0, [first.words(), second.words()]);
            let mut code = load(words.iter().copied());
            let (log, data) = (Log::default(), vec![7; DATA_WORDS]);
            let tagged = random.next(4);
            let parameters: Vec<_> = (0..20)
                .map(|i| match i < tagged {
                    true => tagged_run::Word { value: TAG | i, is_tagged: true },
                    false => tagged_run::Word { value: random.next(16), is_tagged: false },
                })
                .collect();
            let real: Vec<_> = (0..tagged).map(|_| random.next(1 << 20)).collect();
            let known = |word: tagged_run::Word| match word.is_tagged {
                true => real[(word.value & 0xffff) as usize],
                false => word.value,
            };
            let fifo: Vec<_> = parameters.iter().map(|&word| known(word)).collect();
            let (result, ran, _, data_after) = interpret(500, &mut code, 0, &fifo, &data, &log);
            if result == Err(Error::StepLimit) {
                continue;
            }
            let plain = |value: Option<&u32>| tagged_run::Word {
                value: value.copied().unwrap_or(0),
                is_tagged: false,
            };
            let run = tagged_run::run(
                code.words(),
                0,
                &parameters,
                |at| plain(data.get(at as usize)),
                |at| plain(log.registers.get(at as usize)),
            );
            let Some(run) = run else { continue };
            assert_eq!(result, Ok(()), "{words:x?}");
            let methods: Vec<_> =
                run.methods.iter().map(|write| (write.to, known(write.word))).collect();
            assert_eq!(methods, ran.writes, "{words:x?}");
            let mut data = data;
            run.data.iter().for_each(|write| data[write.to as usize] = known(write.word));
            assert_eq!(data, data_after, "{words:x?}");
            followed += 1;
            let writes = run.methods.iter().chain(&run.data);
            moved += u32::from(writes.clone().any(|write| write.word.is_tagged));
        }
        assert!(followed > 1000 && moved > 100, "{followed} {moved}");
    }

    #[test]
    fn what_a_macro_can_read_has_all_that_it_reads() {
        // Behind a jump: data word 3 and register 0x44. The instruction behind the end counts, and no other.
        let jump = Make { lanes: [(24, 24, 24, 24, 2), IDLE.lanes[1]], ..IDLE };
        let read = |op, at, end| Make { end, lanes: [(op, 0, 25, 24, at), IDLE.lanes[1]], ..IDLE };
        let code = [jump, IDLE, read(30, 3, true), read(22, 0x44, false), read(30, 5, false)];
        let words: Vec<u32> = code.iter().flat_map(|it| it.words()).collect();
        let reads = tagged_run::Reads::of(&words, 0);
        assert_eq!((reads.data, reads.registers), (Some(vec![3]), Some(vec![0x44])));
        // An address that is a parameter.
        let unknown =
            Make { end: true, lanes: [(30, 0, 28, 24, 0), IDLE.lanes[1]], ..IDLE }.words();
        let reads = tagged_run::Reads::of(&[unknown, IDLE.words()].concat(), 0);
        assert_eq!((reads.data, reads.registers), (None, Some(vec![])));
    }

    #[test]
    fn loads_go_on_behind_what_a_read_of_memory_added() {
        // From native_macro_fifo.cpp (upstream reference): the first parameter goes to 0x158, which adds one, and the next two out.
        let send = |method, end| Make {
            end,
            lanes: [(0, 24, 24, 24, method), IDLE.lanes[1]],
            out: [(5, 3), (0, 0)],
            ..IDLE
        };
        let code = [send(0x158, false), send(0x200, true), send(0x201, false)];
        assert_eq!(call(&code, &[2, 5]), (Ok(()), vec![(0x158, 2), (0x200, 5), (0x201, 0xabc)]));
        // Verify zero-copy `Program::run_slice` splices remaining words into `fifo` when 0x158
        // appends parameters mid-execution.
        let loaded = load(code.iter().map(|it| it.words()));
        if let Some(program) = Program::new(&loaded.instructions()) {
            let mut log = Log::default();
            let mut scratch = Vec::new();
            let result = program.run_slice(9, 0, &[2, 5], &mut scratch, &mut [], &mut log);
            assert_eq!(
                (result, log.writes),
                (Ok(()), vec![(0x158, 2), (0x200, 5), (0x201, 0xabc)])
            );
        }
        let refused = [send(0x200, false), send(0xe00, true), send(0x202, false)];
        assert_eq!(call(&refused, &[5, 6, 7]), (Err(Error::UnsupportedEmit), vec![(0x200, 5)]));
    }

    #[test]
    fn a_kept_call_sees_the_data_at_each_of_its_writes_to_memory() {
        // Data word 0 becomes 1 and goes to memory with 0x159, and then the same with 2.
        let step = |value, end| Make {
            end,
            lanes: [(31, 24, 24, 25, value), (0, 24, 24, 24, 0x159)],
            out: [(6, 5), (0, 0)],
            ..IDLE
        };
        let mut code = load([step(1, false), step(2, true), IDLE].iter().map(|it| it.words()));
        let mut memo = Memo::default();
        let expected = interpret(9, &mut code, 0, &[], &[0; 4], &Log::default());
        for _ in 0..2 {
            let (mut log, mut data) = (Log::default(), [0; 4]);
            memo.run(9, 0, &mut code, 0, &mut Vec::new(), &mut data, &mut log).unwrap();
            assert_eq!(log, expected.1);
        }
    }

    #[test]
    fn code_that_is_loaded_again_is_taken_apart_again() {
        let send = |value| Make {
            end: true,
            lanes: [(0, 24, 24, 24, 0x100), (0, 24, 24, 24, value)],
            out: [(5, 6), (0, 0)],
            ..IDLE
        };
        let mut code = load([send(1).words(), IDLE.words()].into_iter());
        for value in [1, 2] {
            let new = send(value).words();
            new.iter().enumerate().for_each(|(at, word)| assert!(code.set(at, *word)));
            let mut log = Log::default();
            run(9, &mut code, 0, &mut Vec::new(), &mut [], &mut log).unwrap();
            assert_eq!(log.writes, [(0x100, value)]);
        }
    }

    #[test]
    fn fast_read_mask_triggers_lazy_sync_only_on_back_owned_registers() {
        struct LazyHost {
            values: [u32; 16],
            back_values: [u32; 16],
            fast_read: [u8; 16],
            synced: Vec<u32>,
            writes: Vec<(u32, u32)>,
        }
        impl Host for LazyHost {
            fn registers(&self) -> Registers<'_> {
                Registers {
                    values: &self.values,
                    fast_read: Some(&self.fast_read),
                    unchanged: None,
                }
            }
            fn read_register(&mut self, method: u32) -> u32 {
                self.synced.push(method);
                let idx = method as usize;
                self.values[idx] = self.back_values[idx];
                self.fast_read[idx] = 1;
                self.values[idx]
            }
            fn write(&mut self, method: u32, value: u32, _: &mut Vec<u32>, _: &mut [u32]) -> bool {
                self.writes.push((method, value));
                true
            }
        }
        // Read reg 2 (fast, mask=1), read reg 5 (slow, mask=0), read reg 5 again (now mask=1),
        // emit all three to method 0x100..=0x102.
        let read_emit = |reg, method, end| Make {
            end,
            lanes: [(22, 0, 25, 24, reg), (0, 24, 24, 24, method)],
            out: [(6, 1), (0, 0)],
            ..IDLE
        };
        let mut code = load(
            [read_emit(2, 0x100, false), read_emit(5, 0x101, true), read_emit(5, 0x102, false)]
                .iter()
                .map(|it| it.words()),
        );
        let mk = || {
            let mut fast_read = [1u8; 16];
            fast_read[5] = 0;
            let mut values = [0u32; 16];
            values[2] = 0x2222;
            values[5] = 0xdead;
            let mut back_values = values;
            back_values[5] = 0x5555;
            LazyHost { values, back_values, fast_read, synced: Vec::new(), writes: Vec::new() }
        };
        let mut interp = mk();
        run(16, &mut code, 0, &mut Vec::new(), &mut [], &mut interp).unwrap();
        assert_eq!(interp.synced, vec![5]);
        assert_eq!(interp.writes, vec![(0x100, 0x2222), (0x101, 0x5555), (0x102, 0x5555)]);
        if let Some(program) = Program::new(&code.instructions()) {
            let mut jit = mk();
            program.run(16, 0, &mut Vec::new(), &mut [], &mut jit).unwrap();
            assert_eq!(jit.synced, vec![5]);
            assert_eq!(jit.writes, vec![(0x100, 0x2222), (0x101, 0x5555), (0x102, 0x5555)]);
        }
    }
}
