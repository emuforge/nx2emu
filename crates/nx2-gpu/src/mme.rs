//! The macro engine of Turing and later: small programs that turn a few parameters into many methods.
//!
//! An instruction has 96 bits: two operations on 24 registers, and two outputs. What they do is from Mesa's simulator
//! (`mme_tu104_sim.c`, MIT), as Lichii has it (`macro_turing.h`).

/// Words of macro code that fit in its memory.
pub const CODE_WORDS: usize = 0x8000;
/// Words of the memory that macros keep values in.
pub const DATA_WORDS: usize = 0xc00;
/// Instructions of one call. More is taken for a loop without an end.
const LONGEST: u32 = 1_000_000;

/// What a macro reaches outside of itself.
pub trait Host {
    /// The value of a register of the class.
    fn read(&mut self, method: u32) -> u32;
    /// Writes a method. It can add to the end of `fifo`, which the macro reads its parameters from, and change `data`. `false`
    /// for a method that a macro cannot write, which ends it.
    fn write(&mut self, method: u32, value: u32, fifo: &mut Vec<u32>, data: &mut [u32]) -> bool;
}

/// The code of macros. Each instruction is taken apart once, when it runs first.
#[derive(Default)]
pub struct Code {
    words: Vec<u32>,
    steps: Vec<Step>,
}

impl Code {
    /// Room for `count` words, which are 0.
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self { words: vec![0; count], steps: vec![Step::default(); count / 3] }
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

/// The fields of an instruction.
struct Fields {
    end: bool,
    mode: u32,
    predicate: u32,
    op: [u32; 2],
    to: [u32; 2],
    a: [u32; 2],
    b: [u32; 2],
    imm: [u32; 2],
    method: [u32; 2],
    emit: [u32; 2],
}

impl Fields {
    /// Of three words as they were loaded: the first has the highest bits.
    fn new(words: [u32; 3]) -> Self {
        let bits = u128::from(words[2]) | u128::from(words[1]) << 32 | u128::from(words[0]) << 64;
        let field = |low: u32, count: u32| (bits >> low) as u32 & ((1 << count) - 1);
        Self {
            end: field(0, 1) == 1,
            mode: field(1, 4),
            predicate: field(5, 5),
            op: [field(10, 5), field(46, 5)],
            to: [field(15, 5), field(51, 5)],
            a: [field(20, 5), field(56, 5)],
            b: [field(25, 5), field(61, 5)],
            imm: [field(30, 16), field(66, 16)],
            method: [field(82, 3), field(89, 3)],
            emit: [field(85, 4), field(92, 4)],
        }
    }

    /// Whether it takes the next parameter as its load `i`.
    fn loads(&self, i: u32) -> bool {
        let (register, output) = (28 + i, 3 + i);
        self.predicate == register
            || self.a.contains(&register)
            || self.b.contains(&register)
            || self.method.contains(&output)
            || self.emit.contains(&output)
    }

    /// Which of the two operations and two outputs happen, one bit each.
    fn mask(&self, predicate: bool) -> u32 {
        const MODES: [&[u8; 4]; 16] = [
            b"UUUU", b"TTTT", b"FFFF", b"TTUU", b"FFUU", b"TFUU", b"TUUU", b"FUUU", b"UUTT",
            b"UUTF", b"UUTU", b"UUFT", b"UUFF", b"UUFU", b"UUUT", b"UUUF",
        ];
        // T is left out when the predicate is true, and F when it is false.
        let not = if predicate { b'T' } else { b'F' };
        let mode = MODES[self.mode as usize];
        (0..4).filter(|i| mode[*i] != not).map(|i| 1 << i).sum()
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
    /// The registers that it may read, a bit each.
    reads: u32,
    /// The registers that each operation writes.
    writes: [u32; 2],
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
        let it = Fields::new(words);
        let [low, high] = it.imm;
        let mut is_odd = false;
        let mut reads = 0;
        let mut place = |from: u32, lane: u8| match from {
            0..24 => {
                reads |= 1 << from;
                from as u8
            }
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
            reads,
            writes: it.to.map(|to| if to < 24 { 1 << to } else { 0 }),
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

/// Where a macro is.
struct Machine {
    numbers: Numbers,
    /// Which registers were written.
    written: u32,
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

/// Runs the macro at instruction `start` with the parameters in `fifo`.
///
/// # Errors
/// What it did that is not allowed or not known. It stops there, and what it wrote before stays.
pub fn run(
    code: &mut Code,
    start: u32,
    fifo: &mut Vec<u32>,
    data: &mut [u32],
    host: &mut impl Host,
) -> Result<(), &'static str> {
    run_for(LONGEST, code, start, fifo, data, host)
}

/// The same for up to `most` instructions.
fn run_for(
    most: u32,
    code: &mut Code,
    start: u32,
    fifo: &mut Vec<u32>,
    data: &mut [u32],
    host: &mut impl Host,
) -> Result<(), &'static str> {
    let mut machine = Machine::new(start);
    for _ in 0..most {
        let Code { words, steps } = &mut *code;
        let at = machine.pc as usize;
        let step = steps.get_mut(at).ok_or("it leaves its code")?;
        let words = || [words[at * 3], words[at * 3 + 1], words[at * 3 + 2]];
        if !step.is_ready {
            *step = Step::new(words());
        }
        let is_done = if machine.can(step, fifo) {
            machine.quickly(step, fifo, data, host)?
        } else {
            machine.slowly(&Fields::new(words()), fifo, data, host)?
        };
        if is_done {
            return Ok(());
        }
    }
    Err("it does not end")
}

impl Machine {
    fn new(start: u32) -> Self {
        Self {
            numbers: [0; 64],
            written: 0,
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

    /// Whether nothing about an instruction needs a closer look: it is known, all registers that it may read were written, and
    /// its parameters are there.
    fn can(&self, it: &Step, fifo: &[u32]) -> bool {
        let taken = self.taken + it.loads.count_ones() as usize;
        !it.is_odd && it.reads & !self.written == 0 && taken <= fifo.len()
    }

    /// Runs an instruction that [`Machine::can`] is true for. Whether it was the last.
    #[inline(always)]
    fn quickly(
        &mut self,
        it: &Step,
        fifo: &mut Vec<u32>,
        data: &mut [u32],
        host: &mut impl Host,
    ) -> Result<bool, &'static str> {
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
                self.written |= it.writes[lane];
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
        it: &Fields,
        fifo: &mut Vec<u32>,
        data: &mut [u32],
        host: &mut impl Host,
    ) -> Result<bool, &'static str> {
        let mut load = [0; 2];
        for i in 0..2 {
            if it.loads(i) {
                load[i as usize] = *fifo.get(self.taken).ok_or("it needs more parameters")?;
                self.taken += 1;
            }
        }
        // Both operations read the registers before either writes one.
        let get = |machine: &Self, from: u32, lane: usize| match from {
            0..24 if machine.written >> from & 1 == 1 => Ok(machine.numbers[from as usize]),
            0..24 => Err("it reads a register that it did not write"),
            24 => Ok(0),
            25 => Ok(it.imm[lane] as u16 as i16 as u32),
            26 => Ok(it.imm[1 - lane] as u16 as i16 as u32),
            27 => Ok(it.imm[0] << 16 | it.imm[1]),
            28 | 29 => Ok(load[from as usize - 28]),
            _ => Err("it reads register 30 or 31"),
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
                to @ 0..24 => {
                    self.numbers[to as usize] = value;
                    self.written |= 1 << to;
                }
                24 => {}
                _ => return Err("it writes a register that there is not"),
            }
        }
        let output = |from: u32| {
            Ok(match from {
                1 | 2 => results[from as usize - 1],
                3 | 4 => load[from as usize - 3],
                5 | 6 => it.imm[from as usize - 5],
                8 | 9 => it.imm[from as usize - 8] >> 12,
                10 => it.imm[0] << 16 | it.imm[1],
                _ => return Err("an output that is not known"),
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
    ) -> Result<u32, &'static str> {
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
            7 => return Err("an extended operation that is not known"),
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
                    return Err("it puts bits behind the end of a word");
                }
                let bits = (1 << count) - 1;
                x & !(bits << to) | (y >> from & bits) << to
            }
            op @ 17..=21 => 0_u32.wrapping_sub(u32::from(holds(op))),
            22 => host.read(x.wrapping_add(y) & 0xffff),
            23 if self.again != 0 || imm < 2 => return Err("a loop inside a loop"),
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
            30 => *data.get(x as usize).ok_or("it reads behind its data")?,
            31 => {
                *data.get_mut(x as usize).ok_or("it writes behind its data")? = y;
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
    ) -> Result<(), &'static str> {
        if !host.write(self.method, value, fifo, data) {
            return Err("it writes a method that it cannot");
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
    use super::*;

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

    #[derive(Default)]
    struct Log(Vec<(u32, u32)>);
    impl Host for Log {
        fn read(&mut self, method: u32) -> u32 {
            method * 10
        }
        fn write(&mut self, method: u32, value: u32, fifo: &mut Vec<u32>, _: &mut [u32]) -> bool {
            self.0.push((method, value));
            if method == 0x158 {
                fifo.push(0xabc);
            }
            true
        }
    }

    fn load(instructions: impl Iterator<Item = [u32; 3]>) -> Code {
        let words: Vec<u32> = instructions.flatten().collect();
        let mut code = Code::new(words.len());
        words.iter().enumerate().for_each(|(at, word)| assert!(code.set(at, *word)));
        code
    }

    fn call(code: &[Make], fifo: &[u32]) -> (Result<(), &'static str>, Vec<(u32, u32)>) {
        let mut code = load(code.iter().map(|it| it.words()));
        let mut log = Log::default();
        let result = run(&mut code, 0, &mut fifo.to_vec(), &mut [0; 16], &mut log);
        (result, log.0)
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
        assert_eq!(call(&[send, IDLE], &[7]).0, Err("it needs more parameters"));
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
        assert_eq!(call(&[IDLE], &[]).0, Err("it leaves its code"));
        let read = Make { lanes: [(0, 24, 3, 24, 0), IDLE.lanes[1]], ..IDLE };
        assert_eq!(call(&[read], &[]).0, Err("it reads a register that it did not write"));
        let forever = Make { lanes: [(24, 24, 24, 24, 0), IDLE.lanes[1]], ..IDLE };
        assert_eq!(call(&[forever], &[]).0, Err("it does not end"));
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
            if self.next(40) == 0 {
                return [self.next(u32::MAX), self.next(u32::MAX), self.next(u32::MAX)];
            }
            let mode = if self.next(3) == 0 { self.next(16) } else { 0 };
            let predicate = [24, 28, self.next(4), self.next(32)][self.next(4) as usize];
            let lanes = std::array::from_fn(|_| {
                let op = [0, 0, 16, 30, 31, self.next(32)][self.next(6) as usize];
                let to = [24, self.next(4), self.next(4), self.next(26)][self.next(4) as usize];
                let mut from = || {
                    [24, 25, 24 + self.next(7), self.next(4), self.next(4)][self.next(5) as usize]
                };
                let (a, b) = (from(), from());
                (op, to, a, b, [self.next(20), self.next(0x10000)][self.next(2) as usize])
            });
            let out = std::array::from_fn(|_| {
                let mut output = || [0, 0, self.next(11), self.next(7)][self.next(4) as usize];
                (output(), output())
            });
            Make { end: self.next(12) == 0, mode, predicate, lanes, out }.words()
        }
    }

    #[test]
    fn an_instruction_that_was_taken_apart_does_what_its_fields_say() {
        const MOST: u32 = 200;
        let mut random = Random(0x1234_5678_9abc_def1);
        let mut ends = [0; 2];
        for _ in 0..20_000 {
            let count = 2 + random.next(12);
            let mut words: Vec<_> = (0..count).map(|_| random.instruction()).collect();
            // Four registers have something, so that not every macro stops at the first.
            let first = Make { lanes: [(0, 0, 28, 25, 3), (0, 1, 25, 24, random.next(9))], ..IDLE };
            let second = Make { lanes: [(0, 2, 28, 24, 0), (0, 3, 25, 24, 0x1234)], ..IDLE };
            words.splice(0..0, [first.words(), second.words()]);
            let parameters: Vec<u32> = (0..2 + random.next(20)).map(|_| random.next(20)).collect();
            let mut code = load(words.iter().copied());
            // The second time, all of it was taken apart before.
            for _ in 0..2 {
                let (mut fifo, mut data, mut log) = (parameters.clone(), [7; 16], Log::default());
                let result = run_for(MOST, &mut code, 0, &mut fifo, &mut data, &mut log);
                let (mut slow_fifo, mut slow_data, mut slow_log) =
                    (parameters.clone(), [7; 16], Log::default());
                let mut machine = Machine::new(0);
                let mut slow = Err("it does not end");
                for _ in 0..MOST {
                    let Some(&words) = words.get(machine.pc as usize) else {
                        slow = Err("it leaves its code");
                        break;
                    };
                    let it = Fields::new(words);
                    match machine.slowly(&it, &mut slow_fifo, &mut slow_data, &mut slow_log) {
                        Ok(false) => {}
                        Ok(true) => {
                            slow = Ok(());
                            break;
                        }
                        Err(why) => {
                            slow = Err(why);
                            break;
                        }
                    }
                }
                assert_eq!((result, &log.0, data), (slow, &slow_log.0, slow_data), "{words:x?}");
                assert_eq!(fifo, slow_fifo);
                ends[usize::from(result.is_err() && log.0.len() > 1)] += 1;
            }
        }
        // Many did nothing wrong, and many did something before they were stopped.
        assert!(ends[0] > 1000 && ends[1] > 1000, "{ends:?}");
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
            run(&mut code, 0, &mut Vec::new(), &mut [], &mut log).unwrap();
            assert_eq!(log.0, [(0x100, value)]);
        }
    }
}
