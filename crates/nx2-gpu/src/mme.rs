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
    /// Writes a method. It can add to the end of `fifo`, which the macro reads its parameters from, and change `data`.
    fn write(&mut self, method: u32, value: u32, fifo: &mut Vec<u32>, data: &mut [u32]);
}

/// The fields of an instruction.
struct Code {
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

impl Code {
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

/// Runs the macro at instruction `start` with the parameters in `fifo`.
///
/// # Errors
/// What it did that is not allowed or not known. It stops there, and what it wrote before stays.
pub fn run(
    code: &[u32],
    start: u32,
    fifo: &mut Vec<u32>,
    data: &mut [u32],
    host: &mut dyn Host,
) -> Result<(), &'static str> {
    let mut registers = [0; 24];
    let mut written = 0_u32;
    let (mut carry, mut method, mut step) = (0, 0, 0);
    let (mut pc, mut taken) = (start, 0);
    // Instructions of a loop, and how often it goes round again.
    let (mut again, mut first, mut last) = (0, 0, 0);
    let mut ending = false;
    for _ in 0..LONGEST {
        let at = pc as usize * 3;
        let words = code.get(at..at + 3).ok_or("it leaves its code")?;
        let it = Code::new([words[0], words[1], words[2]]);
        let mut load = [0; 2];
        for i in 0..2 {
            if it.loads(i) {
                load[i as usize] = *fifo.get(taken).ok_or("it needs more parameters")?;
                taken += 1;
            }
        }
        // Both operations read the registers before either writes one.
        let get = |from: u32, lane: usize| match from {
            0..24 if written >> from & 1 == 1 => Ok(registers[from as usize]),
            0..24 => Err("it reads a register that it did not write"),
            24 => Ok(0),
            25 => Ok(it.imm[lane] as u16 as i16 as u32),
            26 => Ok(it.imm[1 - lane] as u16 as i16 as u32),
            27 => Ok(it.imm[0] << 16 | it.imm[1]),
            28 | 29 => Ok(load[from as usize - 28]),
            _ => Err("it reads register 30 or 31"),
        };
        let mask = if it.mode == 0 { 15 } else { it.mask(get(it.predicate, 0)? != 0) };
        let mut operands = [(0, 0); 2];
        for lane in 0..2 {
            if mask >> lane & 1 == 1 {
                operands[lane] = (get(it.a[lane], lane)?, get(it.b[lane], lane)?);
            }
        }
        let mut next = pc + 1;
        let (mut stays, mut stops) = (false, false);
        let mut results = [0; 2];
        for lane in 0..2 {
            if mask >> lane & 1 == 0 {
                continue;
            }
            let ((x, y), imm) = (operands[lane], it.imm[lane]);
            let holds = |op: u32| match op {
                17 | 25 => (x as i32) < y as i32,
                18 | 26 => x < y,
                19 | 27 => x as i32 <= y as i32,
                20 | 28 => x <= y,
                _ => x == y,
            };
            let value = match it.op[lane] {
                0 => {
                    let (sum, over) = x.overflowing_add(y);
                    carry = u32::from(over);
                    sum
                }
                1 => x.wrapping_add(y).wrapping_add(carry),
                2 => {
                    let (rest, under) = x.overflowing_sub(y);
                    carry = u32::from(under);
                    rest
                }
                3 => x.wrapping_sub(y).wrapping_sub(carry),
                op @ (4 | 6) => {
                    let product = match op {
                        4 => (i64::from(x as i32) * i64::from(y as i32)) as u64,
                        _ => u64::from(x) * u64::from(y),
                    };
                    carry = (product >> 32) as u32;
                    product as u32
                }
                5 => carry,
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
                23 if again != 0 || imm < 2 => return Err("a loop inside a loop"),
                23 => {
                    if x == 0 {
                        next = pc + imm;
                    } else {
                        (again, first, last) = (x - 1, pc + 1, pc + imm - 1);
                    }
                    0
                }
                24 => {
                    next = pc + (imm & 0x7fff);
                    0
                }
                op @ 25..=29 => {
                    if holds(op) == (imm >> 15 == 1) {
                        // 13 bits with a sign. The lowest value ends the macro.
                        let offset = ((imm << 19) as i32) >> 19;
                        if offset == -4096 {
                            stops = true;
                        } else {
                            next = pc.wrapping_add_signed(offset);
                            stays = imm >> 14 & 1 == 1;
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
            };
            results[lane] = value;
            match it.to[lane] {
                to @ 0..24 => {
                    registers[to as usize] = value;
                    written |= 1 << to;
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
                let to = output(it.method[lane])?;
                (method, step) = (to & 0xfff, to >> 12 & 15);
            }
            if it.emit[lane] != 0 {
                host.write(method, output(it.emit[lane])?, fifo, data);
                method += step;
            }
        }
        // The instruction after the one with the end still runs.
        if ending || stops {
            return Ok(());
        }
        ending = it.end && !stays;
        if again > 0 && pc == last {
            again -= 1;
            next = first;
        }
        pc = next;
    }
    Err("it does not end")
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
        fn write(&mut self, method: u32, value: u32, fifo: &mut Vec<u32>, _: &mut [u32]) {
            self.0.push((method, value));
            if method == 0x158 {
                fifo.push(0xabc);
            }
        }
    }

    fn call(code: &[Make], fifo: &[u32]) -> (Result<(), &'static str>, Vec<(u32, u32)>) {
        let code: Vec<u32> = code.iter().flat_map(|it| it.words()).collect();
        let mut log = Log::default();
        let result = run(&code, 0, &mut fifo.to_vec(), &mut [0; 16], &mut log);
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
}
