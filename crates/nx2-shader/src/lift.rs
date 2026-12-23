//! Machine code into the intermediate form: blocks from branches, and values from registers.

use crate::ir::{Block, End, Function, Input, Op, Program, Rounding, Value};
use crate::isa::{self, Field, Instruction, Op as Code};
use crate::{Environment, Error};
use std::collections::{BTreeMap, BTreeSet};

/// Registers, uniform registers, predicates and uniform predicates in one row.
const UNIFORM: usize = 256;
const PREDICATES: usize = 320;
const UNIFORM_PREDICATES: usize = 328;
const STATE: usize = 336;
/// More instructions than any program has, so that a wrong address does not run on.
const LIMIT: usize = 1 << 17;

type State = Vec<Value>;

/// Instructions without a branch between them, by where they start and end.
struct Range {
    start: u32,
    end: u32,
}

fn always(instruction: &Instruction) -> bool {
    instruction.guard().is_true()
        && instruction.predicate(Field::PredicateIn).is_none_or(isa::Predicate::is_true)
        && instruction.predicate(Field::PredicateIn2).is_none_or(isa::Predicate::is_true)
}

fn unsupported(offset: u32, instruction: &Instruction) -> Error {
    Error::Instruction {
        offset,
        bits: instruction.bits(),
        name: Some(instruction.name()),
        unknown: instruction.unexplained(),
    }
}

fn target(offset: u32, instruction: &Instruction) -> Result<u32, Error> {
    let distance = instruction.value(Field::Target).unwrap_or_default();
    u32::try_from(i64::from(offset) + 16 + distance)
        .ok()
        .filter(|target| target % 16 == 0)
        .ok_or_else(|| Error::Other(format!("the branch at {offset:#x} leaves the program")))
}

/// Everything that can be reached from the entry, and where blocks start.
fn discover(
    environment: &mut dyn Environment,
) -> Result<(BTreeMap<u32, Instruction>, BTreeSet<u32>), Error> {
    let mut code = BTreeMap::new();
    let mut starts = BTreeSet::from([0]);
    let mut work = vec![0];
    while let Some(mut offset) = work.pop() {
        while !code.contains_key(&offset) {
            let bits = environment
                .instruction(offset)
                .filter(|_| code.len() < LIMIT)
                .ok_or_else(|| Error::Other(format!("the program runs on at {offset:#x}")))?;
            let instruction = isa::decode(bits).map_err(|error| Error::Instruction {
                offset,
                bits,
                name: error.name,
                unknown: error.unknown,
            })?;
            code.insert(offset, instruction);
            match instruction.op() {
                Code::Bra => {
                    let target = target(offset, &instruction)?;
                    starts.insert(target);
                    work.push(target);
                }
                Code::Exit => {}
                Code::Brx | Code::Call | Code::Ret | Code::Kill => {
                    return Err(unsupported(offset, &instruction));
                }
                _ => {
                    offset += 16;
                    continue;
                }
            }
            starts.insert(offset + 16);
            if always(&instruction) {
                break;
            }
            offset += 16;
        }
    }
    Ok((code, starts))
}

/// Reads a program from its entry.
pub fn lift(environment: &mut dyn Environment) -> Result<Program, Error> {
    let (code, starts) = discover(environment)?;
    let mut ranges: Vec<Range> = Vec::new();
    for &offset in code.keys() {
        match ranges.last_mut() {
            Some(range) if range.end == offset && !starts.contains(&offset) => range.end += 16,
            _ => ranges.push(Range { start: offset, end: offset + 16 }),
        }
    }
    let by_start: BTreeMap<u32, usize> =
        ranges.iter().enumerate().map(|(at, range)| (range.start, at)).collect();

    // Where each range goes: when its branch is taken, and when it is not. `None` is the end of the program.
    let mut ways: Vec<(Option<usize>, Option<usize>)> = Vec::new();
    for range in &ranges {
        let last = range.end - 16;
        let instruction = &code[&last];
        let next = by_start.get(&range.end).copied();
        ways.push(match instruction.op() {
            Code::Bra => {
                let taken = Some(by_start[&target(last, instruction)?]);
                (taken, if always(instruction) { taken } else { next })
            }
            Code::Exit => (None, if always(instruction) { None } else { next }),
            _ => (next, next),
        });
    }

    // Reverse postorder, with an entry of its own in front, as nothing may go back to that.
    let mut order = Vec::new();
    let mut seen = vec![false; ranges.len()];
    seen[0] = true;
    let mut stack = vec![(0, 0)];
    while let Some((at, step)) = stack.pop() {
        let (taken, not_taken) = ways[at];
        let next = match step {
            0 => taken,
            1 => not_taken,
            _ => {
                order.push(at);
                continue;
            }
        };
        stack.push((at, step + 1));
        if let Some(next) = next
            && !std::mem::replace(&mut seen[next], true)
        {
            stack.push((next, 0));
        }
    }
    order.reverse();
    let mut number = vec![usize::MAX; ranges.len()];
    for (at, &range) in order.iter().enumerate() {
        number[range] = at + 1;
    }

    let mut lift = Lift {
        program: Program::default(),
        block: 0,
        state: Vec::new(),
        offset: 0,
        guard: Value(0),
    };
    let empty = || Block { from: Vec::new(), instructions: Vec::new(), end: End::Exit };
    lift.program.blocks = (0..=order.len()).map(|_| empty()).collect();
    lift.program.blocks[0].end = End::Jump(1);
    lift.program.blocks[1].from.push(0);
    for &range in &order {
        let (taken, not_taken) = ways[range];
        for to in [taken, not_taken].into_iter().flatten() {
            let from = &mut lift.program.blocks[number[to]].from;
            if !from.contains(&number[range]) {
                from.push(number[range]);
            }
        }
    }

    // Nothing says what registers hold at the start. They are zero here.
    let (zero, no) = (lift.number(0), lift.truth(false));
    let mut entry = vec![zero; STATE];
    entry[PREDICATES..].fill(no);
    let mut ends: Vec<Option<State>> = vec![None; order.len() + 1];
    ends[0] = Some(entry);
    // Phis whose arguments are not known yet, as the block before them comes later: block, register, phi.
    let mut open = Vec::new();
    for (at, &range) in order.iter().enumerate() {
        let block = at + 1;
        lift.block = block;
        let from = lift.program.blocks[block].from.clone();
        let known: Option<Vec<&State>> = from.iter().map(|&from| ends[from].as_ref()).collect();
        let mut state = State::with_capacity(STATE);
        for register in 0..STATE {
            let arguments: Option<Vec<Value>> =
                known.as_ref().map(|known| known.iter().map(|state| state[register]).collect());
            state.push(match arguments {
                Some(arguments) if arguments.iter().all(|&value| value == arguments[0]) => {
                    arguments[0]
                }
                arguments => {
                    let phi = Op::Phi { truth: register >= PREDICATES };
                    let value = lift.emit(phi, arguments.as_deref().unwrap_or_default());
                    if arguments.is_none() {
                        open.push((block, register, value));
                    }
                    value
                }
            });
        }
        lift.state = state;
        let Range { start, end } = ranges[range];
        let mut condition = None;
        for (&offset, instruction) in code.range(start..end) {
            lift.offset = offset;
            if matches!(instruction.op(), Code::Bra | Code::Exit) {
                condition = Some(lift.taken(instruction));
            } else {
                lift.instruction(instruction)?;
            }
        }
        let (taken, not_taken) = ways[range];
        let condition = condition.unwrap_or_else(|| lift.truth(true));
        let end = match (taken, not_taken) {
            (None, None) => End::Exit,
            (a, b) if a == b => End::Jump(number[a.expect("one of them is a block")]),
            (a, b) => {
                let mut place = |to: Option<usize>| match to {
                    Some(to) => number[to],
                    None => {
                        let from = vec![block];
                        let exit = Block { from, instructions: Vec::new(), end: End::Exit };
                        lift.program.blocks.push(exit);
                        lift.program.blocks.len() - 1
                    }
                };
                End::Branch(condition, place(a), place(b))
            }
        };
        lift.program.blocks[block].end = end;
        ends[block] = Some(lift.state.clone());
    }
    for (block, register, phi) in open {
        let from = &lift.program.blocks[block].from;
        let state = |&from: &usize| ends[from].as_ref().expect("every block is done")[register];
        lift.program.instructions[phi.index()].arguments = from.iter().map(state).collect();
    }
    lift.program.clean();
    Ok(lift.program)
}

struct Lift {
    program: Program,
    block: usize,
    state: State,
    offset: u32,
    /// Whether the instruction runs. It is read once, as an instruction can write its own guard.
    guard: Value,
}

impl Lift {
    fn emit(&mut self, op: Op, arguments: &[Value]) -> Value {
        self.program.emit(self.block, op, arguments)
    }
    fn number(&mut self, value: u32) -> Value {
        self.emit(Op::Const(value), &[])
    }
    fn truth(&mut self, value: bool) -> Value {
        self.emit(Op::Bool(value), &[])
    }

    fn read(&mut self, predicate: isa::Predicate) -> Value {
        let base = if predicate.uniform { UNIFORM_PREDICATES } else { PREDICATES };
        let value = match predicate.index {
            7 => self.truth(true),
            index => self.state[base + usize::from(index)],
        };
        if predicate.negate { self.emit(Op::Invert, &[value]) } else { value }
    }

    /// A predicate operand. One that the instruction does not have holds.
    fn predicate(&mut self, instruction: &Instruction, field: Field) -> Value {
        match instruction.predicate(field) {
            Some(predicate) => self.read(predicate),
            None => self.truth(true),
        }
    }

    /// When a branch or an exit happens.
    fn taken(&mut self, instruction: &Instruction) -> Value {
        let guard = self.read(instruction.guard());
        let first = self.predicate(instruction, Field::PredicateIn);
        let second = self.predicate(instruction, Field::PredicateIn2);
        let both = self.emit(Op::Both, &[guard, first]);
        self.emit(Op::Both, &[both, second])
    }

    /// A register, or the one that is `more` after it.
    fn register(&mut self, value: isa::Value, more: u8) -> Option<Value> {
        let place = match value {
            isa::Value::Register(255) | isa::Value::Uniform(63) => return Some(self.number(0)),
            isa::Value::Register(number) => {
                usize::from(number.checked_add(more).filter(|&n| n < 255)?)
            }
            isa::Value::Uniform(number) => {
                UNIFORM + usize::from(number.checked_add(more).filter(|&n| n < 63)?)
            }
            _ => return None,
        };
        Some(self.state[place])
    }

    /// A source without what is done to it first. `more` is the word, for sources of several.
    fn plain(&mut self, instruction: &Instruction, field: Field, more: u8) -> Result<Value, Error> {
        let unsupported = || unsupported(self.offset, instruction);
        let source = instruction.source(field).ok_or_else(unsupported)?;
        match source.value {
            isa::Value::Immediate(value) if more == 0 => Ok(self.number(value)),
            isa::Value::Constant { bank, offset } if offset % 4 == 0 => {
                let offset = self.number(u32::from(offset) + 4 * u32::from(more));
                Ok(self.emit(Op::LoadConstant { bank }, &[offset]))
            }
            value => {
                let error = unsupported();
                self.register(value, more).ok_or(error)
            }
        }
    }

    /// A source of a float instruction.
    fn float(&mut self, instruction: &Instruction, field: Field) -> Result<Value, Error> {
        let source = instruction.source(field);
        if source.is_some_and(|source| source.part != 0) {
            return Err(unsupported(self.offset, instruction));
        }
        let mut value = self.plain(instruction, field, 0)?;
        if source.is_some_and(|source| source.absolute) {
            let mask = self.number(0x7fff_ffff);
            value = self.emit(Op::And, &[value, mask]);
        }
        if source.is_some_and(|source| source.negate) {
            let sign = self.number(0x8000_0000);
            value = self.emit(Op::Xor, &[value, sign]);
        }
        Ok(value)
    }

    /// A source with all bits inverted where the instruction says so.
    fn inverted(&mut self, instruction: &Instruction, field: Field) -> Result<Value, Error> {
        let value = self.plain(instruction, field, 0)?;
        let negate = instruction.source(field).is_some_and(|source| source.negate);
        Ok(if negate { self.emit(Op::Not, &[value]) } else { value })
    }

    /// Writes where the guard holds.
    fn set(&mut self, place: usize, value: Value) {
        let guard = self.guard;
        let op = if place >= PREDICATES { Op::SelectBool } else { Op::Select };
        self.state[place] = self.emit(op, &[guard, value, self.state[place]]);
    }

    fn write(&mut self, instruction: &Instruction, values: &[Value]) -> Result<(), Error> {
        let (first, end) = match instruction.source(Field::Destination).map(|source| source.value) {
            Some(isa::Value::Register(255) | isa::Value::Uniform(63)) => return Ok(()),
            Some(isa::Value::Register(number)) => (usize::from(number), 255),
            Some(isa::Value::Uniform(number)) => (UNIFORM + usize::from(number), UNIFORM + 63),
            _ => return Err(unsupported(self.offset, instruction)),
        };
        if first + values.len() > end {
            return Err(unsupported(self.offset, instruction));
        }
        for (more, &value) in values.iter().enumerate() {
            self.set(first + more, value);
        }
        Ok(())
    }

    fn write_predicate(&mut self, instruction: &Instruction, field: Field, value: Value) {
        if let Some(predicate) = instruction.predicate(field)
            && predicate.index != 7
        {
            let base = if predicate.uniform { UNIFORM_PREDICATES } else { PREDICATES };
            self.set(base + usize::from(predicate.index), value);
        }
    }

    /// Whether an output predicate is there and takes the value.
    fn writes(instruction: &Instruction, field: Field) -> bool {
        instruction.predicate(field).is_some_and(|predicate| predicate.index != 7)
    }

    fn combine(&mut self, instruction: &Instruction, value: Value) -> Value {
        let other = self.predicate(instruction, Field::PredicateIn);
        let op = match instruction.named(Field::Combine) {
            Some("OR") => Op::Either,
            Some("XOR") => Op::Differ,
            _ => Op::Both,
        };
        self.emit(op, &[value, other])
    }

    /// The two predicates of a comparison: it and its opposite, each combined with the predicate that is read.
    fn compared(&mut self, instruction: &Instruction, value: Value) {
        let first = self.combine(instruction, value);
        let opposite = self.emit(Op::Invert, &[value]);
        let second = self.combine(instruction, opposite);
        self.write_predicate(instruction, Field::PredicateOut, first);
        self.write_predicate(instruction, Field::PredicateOut2, second);
    }

    /// Adds, and says when the sum did not fit in each step.
    fn sum(&mut self, terms: &[Value]) -> (Value, Vec<Value>) {
        let mut sum = terms[0];
        let mut carries = Vec::new();
        for &term in &terms[1..] {
            let new = self.emit(Op::Add, &[sum, term]);
            carries.push(self.emit(Op::Less { signed: false }, &[new, term]));
            sum = new;
        }
        (sum, carries)
    }

    fn any(&mut self, values: &[Value]) -> Value {
        let mut any = self.truth(false);
        for &value in values {
            any = self.emit(Op::Either, &[any, value]);
        }
        any
    }

    fn one_if(&mut self, condition: Value) -> Value {
        let (one, zero) = (self.number(1), self.number(0));
        self.emit(Op::Select, &[condition, one, zero])
    }

    /// Adds with the carry in and out that NAK's constant folding has for IADD3, IADD3.X, LEA and LEA.X.
    fn add(
        &mut self,
        instruction: &Instruction,
        terms: &[(Value, bool)],
        carries: &[Value],
        extended: bool,
    ) -> Result<(), Error> {
        let mut sum = self.number(0);
        for &(term, negate) in terms {
            sum = match (negate, extended) {
                (false, _) => self.emit(Op::Add, &[sum, term]),
                (true, false) => self.emit(Op::Sub, &[sum, term]),
                (true, true) => {
                    let term = self.emit(Op::Not, &[term]);
                    self.emit(Op::Add, &[sum, term])
                }
            };
        }
        for &carry in carries {
            let one = self.one_if(carry);
            sum = self.emit(Op::Add, &[sum, one]);
        }
        let (first, second) = (Field::PredicateOut, Field::PredicateOut2);
        if Self::writes(instruction, first) || Self::writes(instruction, second) {
            let mut all = vec![self.number(0)];
            for &(term, negate) in terms {
                all.push(if negate { self.emit(Op::Not, &[term]) } else { term });
                if negate && !extended {
                    all.push(self.number(1));
                }
            }
            for &carry in carries {
                all.push(self.one_if(carry));
            }
            let (_, over) = self.sum(&all);
            let mut pairs = Vec::new();
            for (at, &a) in over.iter().enumerate() {
                for &b in &over[at + 1..] {
                    pairs.push(self.emit(Op::Both, &[a, b]));
                }
            }
            let (once, twice) = (self.any(&over), self.any(&pairs));
            self.write_predicate(instruction, first, once);
            self.write_predicate(instruction, second, twice);
        }
        self.write(instruction, &[sum])
    }

    /// The two words of a shift of a 64-bit number, for an amount up to 64.
    fn shift(
        &mut self,
        low: Value,
        high: Value,
        by: Value,
        right: bool,
        signed: bool,
    ) -> [Value; 2] {
        let word = self.number(32);
        let rest = self.emit(Op::Sub, &[word, by]);
        let over = self.emit(Op::Sub, &[by, word]);
        let logical = Op::ShiftRight { signed: false };
        if !right {
            let a = self.emit(Op::ShiftLeft, &[high, by]);
            let b = self.emit(logical, &[low, rest]);
            let c = self.emit(Op::ShiftLeft, &[low, over]);
            let ab = self.emit(Op::Or, &[a, b]);
            return [self.emit(Op::ShiftLeft, &[low, by]), self.emit(Op::Or, &[ab, c])];
        }
        let a = self.emit(logical, &[low, by]);
        let b = self.emit(Op::ShiftLeft, &[high, rest]);
        let near = self.emit(Op::Or, &[a, b]);
        let far = self.emit(Op::ShiftRight { signed }, &[high, over]);
        let is_near = self.emit(Op::Less { signed: false }, &[by, word]);
        let low = self.emit(Op::Select, &[is_near, near, far]);
        [low, self.emit(Op::ShiftRight { signed }, &[high, by])]
    }

    /// Three truth or bit values through a table of 8 bits, with `and`, `or`, `xor` and `not` of their kind.
    fn table(&mut self, table: u8, [a, b, c]: [Value; 3], ops: [Op; 4], all: [Value; 2]) -> Value {
        let [and, or, xor, not] = ops;
        let [zeros, ones] = all;
        // The table's low half is for a = 0, and in each half b = 0 comes first.
        let mut two = |table: u8, b: Value, c: Value| match table {
            0b0000 => zeros,
            0b1111 => ones,
            0b1100 => b,
            0b1010 => c,
            0b0011 => self.emit(not, &[b]),
            0b0101 => self.emit(not, &[c]),
            0b1000 => self.emit(and, &[b, c]),
            0b1110 => self.emit(or, &[b, c]),
            0b0110 => self.emit(xor, &[b, c]),
            0b0111 | 0b0001 | 0b1001 => {
                let op = [xor, and, or][usize::from(table == 0b0111) + 2 * usize::from(table == 1)];
                let value = self.emit(op, &[b, c]);
                self.emit(not, &[value])
            }
            0b0100 | 0b1101 => {
                let other = self.emit(not, &[c]);
                self.emit(if table == 0b0100 { and } else { or }, &[b, other])
            }
            _ => {
                let other = self.emit(not, &[b]);
                self.emit(if table == 0b0010 { and } else { or }, &[other, c])
            }
        };
        let (low, high) = (two(table & 15, b, c), two(table >> 4, b, c));
        if table & 15 == table >> 4 {
            return low;
        }
        if table & 15 == !table >> 4 {
            return self.emit(xor, &[a, low]);
        }
        let first = self.emit(and, &[a, high]);
        let other = self.emit(not, &[a]);
        let second = self.emit(and, &[other, low]);
        self.emit(or, &[first, second])
    }

    fn bit_table(&mut self, table: u8, values: [Value; 3]) -> Value {
        let all = [self.number(0), self.number(!0)];
        self.table(table, values, [Op::And, Op::Or, Op::Xor, Op::Not], all)
    }

    fn truth_table(&mut self, table: u8, values: [Value; 3]) -> Value {
        let all = [self.truth(false), self.truth(true)];
        self.table(table, values, [Op::Both, Op::Either, Op::Differ, Op::Invert], all)
    }

    fn compare_floats(&mut self, instruction: &Instruction) -> Result<Value, Error> {
        let flush = instruction.flag(Field::FlushDenormals);
        let a = self.float(instruction, Field::A)?;
        let b = self.float(instruction, Field::B)?;
        let nan = [a, b].map(|value| self.emit(Op::NotANumber, &[value]));
        let nan = self.any(&nan);
        let name = instruction.named(Field::Compare).unwrap_or_default();
        let (name, or_nan) = name.strip_suffix('U').map_or((name, false), |name| (name, true));
        let less = Op::FloatLess { flush };
        let less_equal = Op::FloatLessEqual { flush };
        let value = match name {
            "F" => self.truth(false),
            "T" => self.truth(true),
            "NAN" => nan,
            "NUM" => self.emit(Op::Invert, &[nan]),
            "LT" => self.emit(less, &[a, b]),
            "GT" => self.emit(less, &[b, a]),
            "LE" => self.emit(less_equal, &[a, b]),
            "GE" => self.emit(less_equal, &[b, a]),
            "EQ" => self.emit(Op::FloatEqual { flush }, &[a, b]),
            _ => {
                // Neither equal nor without an order.
                let equal = self.emit(Op::FloatEqual { flush }, &[a, b]);
                let same = self.emit(Op::Either, &[equal, nan]);
                self.emit(Op::Invert, &[same])
            }
        };
        Ok(if or_nan { self.emit(Op::Either, &[value, nan]) } else { value })
    }

    /// Clamps to 0 and 1 where the instruction says so. Not a number becomes 0.
    fn saturate(&mut self, instruction: &Instruction, value: Value) -> Value {
        if !instruction.flag(Field::Saturate) {
            return value;
        }
        let flush = instruction.flag(Field::FlushDenormals);
        let (zero, one) = (self.number(0), self.number(0x3f80_0000));
        let value = self.emit(Op::FloatMax { flush }, &[value, zero]);
        self.emit(Op::FloatMin { flush }, &[value, one])
    }

    fn rounding(instruction: &Instruction) -> Rounding {
        match instruction.named(Field::Rounding) {
            Some("RM") => Rounding::Down,
            Some("RP") => Rounding::Up,
            Some("RZ") => Rounding::Zero,
            _ => Rounding::Even,
        }
    }

    /// The address of a global access: a register or a pair, a uniform register or a pair, and an offset.
    fn address(&mut self, instruction: &Instruction) -> Result<[Value; 2], Error> {
        let mut low = self.plain(instruction, Field::A, 0)?;
        let mut high = self.number(0);
        if instruction.flag(Field::AddressWide) || instruction.flag(Field::Descriptor) {
            high = self.plain(instruction, Field::A, 1)?;
        }
        let mut add = |lift: &mut Self, more: Value, more_high: Value| {
            low = lift.emit(Op::Add, &[low, more]);
            let carry = lift.emit(Op::Less { signed: false }, &[low, more]);
            let carry = lift.one_if(carry);
            high = lift.emit(Op::Add, &[high, more_high]);
            high = lift.emit(Op::Add, &[high, carry]);
        };
        if instruction.has(Field::Base) && !instruction.flag(Field::Descriptor) {
            let base = self.plain(instruction, Field::Base, 0)?;
            let wide = instruction.flag(Field::BaseWide);
            let base_high =
                if wide { self.plain(instruction, Field::Base, 1)? } else { self.number(0) };
            add(self, base, base_high);
        }
        let offset = instruction.value(Field::Offset).unwrap_or_default();
        if offset != 0 {
            let offset_high = self.number((offset >> 32) as u32);
            let offset = self.number(offset as u32);
            add(self, offset, offset_high);
        }
        Ok([low, high])
    }

    fn word_of(&mut self, [low, high]: [Value; 2], word: u32) -> [Value; 2] {
        let more = self.number(word * 4);
        let new = self.emit(Op::Add, &[low, more]);
        let carry = self.emit(Op::Less { signed: false }, &[new, more]);
        let carry = self.one_if(carry);
        [new, self.emit(Op::Add, &[high, carry])]
    }

    fn load_constant(&mut self, instruction: &Instruction) -> Result<Vec<Value>, Error> {
        let Some(isa::Source { value: isa::Value::Constant { bank, offset }, .. }) =
            instruction.source(Field::Constant)
        else {
            return Err(unsupported(self.offset, instruction));
        };
        if instruction.value(Field::Mode).unwrap_or_default() != 0 {
            return Err(unsupported(self.offset, instruction));
        }
        let mut place = self.number(offset.into());
        if instruction.has(Field::A) {
            let index = self.plain(instruction, Field::A, 0)?;
            place = self.emit(Op::Add, &[index, place]);
        }
        let load = Op::LoadConstant { bank };
        let words = match instruction.named(Field::Type) {
            Some("B32") => 1,
            Some("B64") => 2,
            Some(small) => {
                let bits = if small.ends_with("16") { 16 } else { 8 };
                let word = self.emit(load, &[place]);
                let (eight, last) =
                    (self.number(8), self.number(32 / bits * (bits / 8) - bits / 8));
                let byte = self.emit(Op::And, &[place, last]);
                let by = self.emit(Op::Mul, &[byte, eight]);
                let value = self.emit(Op::ShiftRight { signed: false }, &[word, by]);
                return Ok(vec![self.extend(value, bits, small.starts_with('S'))]);
            }
            None => return Err(unsupported(self.offset, instruction)),
        };
        let mut values = Vec::new();
        for word in 0..words {
            let more = self.number(word * 4);
            let place = self.emit(Op::Add, &[place, more]);
            values.push(self.emit(load, &[place]));
        }
        Ok(values)
    }

    /// The lowest bits as a number of 32.
    fn extend(&mut self, value: Value, bits: u32, signed: bool) -> Value {
        let by = self.number(32 - bits);
        let value = self.emit(Op::ShiftLeft, &[value, by]);
        self.emit(Op::ShiftRight { signed }, &[value, by])
    }

    fn instruction(&mut self, instruction: &Instruction) -> Result<(), Error> {
        let offset = self.offset;
        let unsupported = || unsupported(offset, instruction);
        let refuse = |bad: bool| if bad { Err(unsupported()) } else { Ok(()) };
        refuse(instruction.unexplained() != 0)?;
        self.guard = self.read(instruction.guard());
        let flush = instruction.flag(Field::FlushDenormals);
        let signed = instruction.named(Field::Signed).is_some_and(|name| name.starts_with('S'));
        let nearest = Self::rounding(instruction) == Rounding::Even;
        let negated = |field| instruction.source(field).is_some_and(|source| source.negate);
        match instruction.op() {
            // Where threads wait for each other. Nothing that is translated depends on it.
            Code::Nop | Code::Bssy | Code::Bsync | Code::Break | Code::Warpsync => {}

            Code::Fadd => {
                refuse(!nearest)?;
                let a = self.float(instruction, Field::A)?;
                let b = self.float(instruction, Field::B)?;
                let value = self.emit(Op::FloatAdd { flush }, &[a, b]);
                let value = self.saturate(instruction, value);
                self.write(instruction, &[value])?;
            }
            Code::Fmul | Code::Ffma => {
                let scaled = instruction.named(Field::Scale).is_some_and(|name| !name.is_empty());
                refuse(!nearest || scaled)?;
                // With DNZ zero times anything is zero, and denormals count as zero.
                let zero_wins = instruction.flag(Field::ZeroWins);
                let flush = flush || zero_wins;
                let a = self.float(instruction, Field::A)?;
                let b = self.float(instruction, Field::B)?;
                let fused = instruction.op() == Code::Ffma;
                let zero = self.number(0);
                let c = if fused { self.float(instruction, Field::C)? } else { zero };
                let mut value = if fused {
                    self.emit(Op::FloatFused { flush }, &[a, b, c])
                } else {
                    self.emit(Op::FloatMul { flush }, &[a, b])
                };
                if zero_wins {
                    let zeros = [a, b].map(|x| self.emit(Op::FloatEqual { flush }, &[x, zero]));
                    let is_zero = self.any(&zeros);
                    let alone =
                        if fused { self.emit(Op::FloatAdd { flush }, &[zero, c]) } else { zero };
                    value = self.emit(Op::Select, &[is_zero, alone, value]);
                }
                let value = self.saturate(instruction, value);
                self.write(instruction, &[value])?;
            }
            Code::Fmnmx => {
                refuse(instruction.flag(Field::Nan) || instruction.flag(Field::XorSign))?;
                let a = self.float(instruction, Field::A)?;
                let b = self.float(instruction, Field::B)?;
                let least = self.predicate(instruction, Field::PredicateIn);
                let min = self.emit(Op::FloatMin { flush }, &[a, b]);
                let max = self.emit(Op::FloatMax { flush }, &[a, b]);
                let value = self.emit(Op::Select, &[least, min, max]);
                self.write(instruction, &[value])?;
            }
            Code::Fsel => {
                let a = self.float(instruction, Field::A)?;
                let b = self.float(instruction, Field::B)?;
                let first = self.predicate(instruction, Field::PredicateIn);
                let value = self.emit(Op::Select, &[first, a, b]);
                self.write(instruction, &[value])?;
            }
            Code::Fset => {
                let value = self.compare_floats(instruction)?;
                let value = self.combine(instruction, value);
                let (one, zero) = (self.number(0x3f80_0000), self.number(0));
                let value = self.emit(Op::Select, &[value, one, zero]);
                self.write(instruction, &[value])?;
            }
            Code::Fsetp => {
                let value = self.compare_floats(instruction)?;
                self.compared(instruction, value);
            }
            Code::Mufu => {
                refuse(instruction.flag(Field::Half))?;
                let function = match instruction.named(Field::Operation) {
                    Some("COS") => Function::Cos,
                    Some("SIN") => Function::Sin,
                    Some("EX2") => Function::Exp2,
                    Some("LG2") => Function::Log2,
                    Some("RCP") => Function::Reciprocal,
                    Some("RSQ") => Function::ReciprocalRoot,
                    Some("SQRT") => Function::Root,
                    Some("TANH") => Function::Tanh,
                    _ => return Err(unsupported()),
                };
                let x = self.float(instruction, Field::B)?;
                let op = Op::FloatFunction { function, flush: false };
                let value = self.emit(op, &[x]);
                self.write(instruction, &[value])?;
            }
            Code::Frnd => {
                refuse(
                    instruction.named(Field::Format) != Some("TO_F32")
                        || instruction.named(Field::SourceFormat) != Some("FROM_F32"),
                )?;
                let x = self.float(instruction, Field::B)?;
                let op = Op::FloatRound { to: Self::rounding(instruction), flush };
                let value = self.emit(op, &[x]);
                self.write(instruction, &[value])?;
            }
            Code::F2i => {
                refuse(
                    instruction.named(Field::Format) != Some("TO_32")
                        || instruction.named(Field::SourceFormat) != Some("FROM_F32"),
                )?;
                let x = self.float(instruction, Field::B)?;
                let op = Op::FloatRound { to: Self::rounding(instruction), flush };
                let whole = self.emit(op, &[x]);
                let value = self.emit(Op::ToInteger { signed }, &[whole]);
                self.write(instruction, &[value])?;
            }
            Code::I2f => {
                refuse(
                    !nearest
                        || instruction.named(Field::Format) != Some("TO_F32")
                        || instruction.named(Field::SourceFormat) != Some("FROM_32")
                        || instruction.source(Field::B).is_some_and(|source| source.part != 0),
                )?;
                let x = self.plain(instruction, Field::B, 0)?;
                let value = self.emit(Op::ToFloat { signed }, &[x]);
                self.write(instruction, &[value])?;
            }

            Code::Iadd3 | Code::Uiadd3 => {
                let mut terms = Vec::new();
                for field in [Field::A, Field::B, Field::C] {
                    terms.push((self.plain(instruction, field, 0)?, negated(field)));
                }
                let extended = instruction.flag(Field::Extended);
                let carries = if extended {
                    vec![
                        self.predicate(instruction, Field::PredicateIn),
                        self.predicate(instruction, Field::PredicateIn2),
                    ]
                } else {
                    Vec::new()
                };
                self.add(instruction, &terms, &carries, extended)?;
            }
            Code::Lea | Code::Ulea => {
                refuse(instruction.flag(Field::Signed))?;
                let extended = instruction.flag(Field::Extended);
                let a = self.plain(instruction, Field::A, 0)?;
                let b = self.plain(instruction, Field::B, 0)?;
                let by = instruction.value(Field::Shift).unwrap_or_default() as u32;
                let amount = self.number(by);
                let shifted = if instruction.flag(Field::High) {
                    let high = self.plain(instruction, Field::C, 0)?;
                    self.shift(a, high, amount, false, false)[1]
                } else {
                    self.emit(Op::ShiftLeft, &[a, amount])
                };
                let carries = if extended {
                    vec![self.predicate(instruction, Field::PredicateIn)]
                } else {
                    Vec::new()
                };
                let terms =
                    [(shifted, instruction.flag(Field::NegateShifted)), (b, negated(Field::B))];
                self.add(instruction, &terms, &carries, extended)?;
            }
            Code::Imad | Code::Uimad => {
                refuse(
                    instruction.flag(Field::Extended)
                        || Self::writes(instruction, Field::PredicateOut),
                )?;
                let a = self.plain(instruction, Field::A, 0)?;
                let b = self.plain(instruction, Field::B, 0)?;
                let c = self.plain(instruction, Field::C, 0)?;
                let product = self.emit(Op::Mul, &[a, b]);
                let op = if negated(Field::C) { Op::Sub } else { Op::Add };
                let value = self.emit(op, &[product, c]);
                self.write(instruction, &[value])?;
            }
            Code::ImadWide | Code::UimadWide => {
                let number = |field| {
                    let source = instruction.source(field).map(|source| source.value);
                    matches!(source, Some(isa::Value::Immediate(value)) if value != 0)
                };
                refuse(
                    instruction.flag(Field::Extended)
                        || Self::writes(instruction, Field::PredicateOut)
                        || negated(Field::C)
                        || number(Field::C),
                )?;
                let a = self.plain(instruction, Field::A, 0)?;
                let b = self.plain(instruction, Field::B, 0)?;
                let c = self.plain(instruction, Field::C, 0)?;
                let c_high = match instruction.source(Field::C).map(|source| source.value) {
                    Some(isa::Value::Immediate(_)) => self.number(0),
                    _ => self.plain(instruction, Field::C, 1)?,
                };
                let low = self.emit(Op::Mul, &[a, b]);
                let high = self.emit(Op::MulHigh { signed }, &[a, b]);
                let sum = self.emit(Op::Add, &[low, c]);
                let carry = self.emit(Op::Less { signed: false }, &[sum, c]);
                let carry = self.one_if(carry);
                let high = self.emit(Op::Add, &[high, c_high]);
                let high = self.emit(Op::Add, &[high, carry]);
                self.write(instruction, &[sum, high])?;
            }
            Code::Iabs => {
                let x = self.plain(instruction, Field::B, 0)?;
                let zero = self.number(0);
                let minus = self.emit(Op::Sub, &[zero, x]);
                let below = self.emit(Op::Less { signed: true }, &[x, zero]);
                let value = self.emit(Op::Select, &[below, minus, x]);
                self.write(instruction, &[value])?;
            }
            Code::Imnmx => {
                let a = self.plain(instruction, Field::A, 0)?;
                let b = self.plain(instruction, Field::B, 0)?;
                let least = self.predicate(instruction, Field::PredicateIn);
                let min = self.emit(Op::Min { signed }, &[a, b]);
                let max = self.emit(Op::Max { signed }, &[a, b]);
                let value = self.emit(Op::Select, &[least, min, max]);
                self.write(instruction, &[value])?;
            }
            Code::Isetp | Code::Uisetp => {
                let a = self.plain(instruction, Field::A, 0)?;
                let b = self.plain(instruction, Field::B, 0)?;
                let less = Op::Less { signed };
                let equal = self.emit(Op::Equal, &[a, b]);
                let name = instruction.named(Field::Compare).unwrap_or_default();
                let mut value = match name {
                    "F" => self.truth(false),
                    "T" => self.truth(true),
                    "EQ" => equal,
                    "NE" => self.emit(Op::Invert, &[equal]),
                    "LT" => self.emit(less, &[a, b]),
                    "GT" => self.emit(less, &[b, a]),
                    "LE" => {
                        let value = self.emit(less, &[b, a]);
                        self.emit(Op::Invert, &[value])
                    }
                    _ => {
                        let value = self.emit(less, &[a, b]);
                        self.emit(Op::Invert, &[value])
                    }
                };
                // For the high words of a pair the low words decide where the high ones are the same.
                if instruction.flag(Field::Extended) && !matches!(name, "F" | "T") {
                    let low = self.predicate(instruction, Field::PredicateLow);
                    value = self.emit(Op::SelectBool, &[equal, low, value]);
                }
                self.compared(instruction, value);
            }
            Code::Lop3 | Code::Ulop3 => {
                let a = self.plain(instruction, Field::A, 0)?;
                let b = self.plain(instruction, Field::B, 0)?;
                let c = self.plain(instruction, Field::C, 0)?;
                let table = instruction.value(Field::Table).unwrap_or_default() as u8;
                let value = self.bit_table(table, [a, b, c]);
                if Self::writes(instruction, Field::PredicateOut) {
                    let zero = self.number(0);
                    let is_zero = self.emit(Op::Equal, &[value, zero]);
                    let some = self.emit(Op::Invert, &[is_zero]);
                    let other = self.predicate(instruction, Field::PredicateIn);
                    let op = if instruction.flag(Field::Mode) { Op::Both } else { Op::Either };
                    let some = self.emit(op, &[some, other]);
                    self.write_predicate(instruction, Field::PredicateOut, some);
                }
                self.write(instruction, &[value])?;
            }
            Code::Prmt | Code::Uprmt => {
                refuse(instruction.value(Field::Mode).unwrap_or_default() != 0)?;
                let a = self.plain(instruction, Field::A, 0)?;
                let which = self.plain(instruction, Field::B, 0)?;
                let c = self.plain(instruction, Field::C, 0)?;
                let mut value = self.number(0);
                let logical = Op::ShiftRight { signed: false };
                for byte in 0..4 {
                    let part = |lift: &mut Self, at: u32, mask: u32| {
                        let (at, mask) = (lift.number(at), lift.number(mask));
                        let part = lift.emit(logical, &[which, at]);
                        lift.emit(Op::And, &[part, mask])
                    };
                    let place = part(self, byte * 4, 3);
                    let second = part(self, byte * 4 + 2, 1);
                    let sign = part(self, byte * 4 + 3, 1);
                    let (zero, eight) = (self.number(0), self.number(8));
                    let first = self.emit(Op::Equal, &[second, zero]);
                    let word = self.emit(Op::Select, &[first, a, c]);
                    let by = self.emit(Op::Mul, &[place, eight]);
                    let found = self.emit(logical, &[word, by]);
                    let plain = self.extend(found, 8, false);
                    let wide = self.extend(found, 8, true);
                    let spread = {
                        let by = self.number(8);
                        let value = self.emit(Op::ShiftRight { signed: true }, &[wide, by]);
                        let mask = self.number(0xff);
                        self.emit(Op::And, &[value, mask])
                    };
                    let is_plain = self.emit(Op::Equal, &[sign, zero]);
                    let found = self.emit(Op::Select, &[is_plain, plain, spread]);
                    let by = self.number(byte * 8);
                    let found = self.emit(Op::ShiftLeft, &[found, by]);
                    value = self.emit(Op::Or, &[value, found]);
                }
                self.write(instruction, &[value])?;
            }
            Code::Shf | Code::Ushf => {
                let low = self.plain(instruction, Field::A, 0)?;
                let by = self.plain(instruction, Field::B, 0)?;
                let high = self.plain(instruction, Field::C, 0)?;
                let kind = instruction.named(Field::Type).unwrap_or_default();
                let bits = if kind.ends_with("64") { 64 } else { 32 };
                let by = if instruction.flag(Field::Wrap) {
                    let mask = self.number(bits - 1);
                    self.emit(Op::And, &[by, mask])
                } else {
                    let most = self.number(bits);
                    self.emit(Op::Min { signed: false }, &[by, most])
                };
                let right = instruction.flag(Field::Right);
                let words = self.shift(low, high, by, right, kind.starts_with('S'));
                let word = words[usize::from(instruction.flag(Field::High))];
                self.write(instruction, &[word])?;
            }
            Code::Sgxt | Code::Usgxt | Code::Bmsk | Code::Ubmsk => {
                let a = self.plain(instruction, Field::A, 0)?;
                let mut b = self.plain(instruction, Field::B, 0)?;
                if instruction.flag(Field::Wrap) {
                    let mask = self.number(31);
                    b = self.emit(Op::And, &[b, mask]);
                }
                let word = self.number(32);
                let width = self.emit(Op::Min { signed: false }, &[b, word]);
                let value = if matches!(instruction.op(), Code::Bmsk | Code::Ubmsk) {
                    let ones = self.number(!0);
                    let above = self.emit(Op::ShiftLeft, &[ones, width]);
                    let mask = self.emit(Op::Not, &[above]);
                    let at = if instruction.flag(Field::Wrap) {
                        let mask = self.number(31);
                        self.emit(Op::And, &[a, mask])
                    } else {
                        a
                    };
                    self.emit(Op::ShiftLeft, &[mask, at])
                } else {
                    let rest = self.emit(Op::Sub, &[word, width]);
                    let top = self.emit(Op::ShiftLeft, &[a, rest]);
                    let value = self.emit(Op::ShiftRight { signed }, &[top, rest]);
                    // Without a width all is shifted out, also the sign.
                    let zero = self.number(0);
                    let none = self.emit(Op::Equal, &[width, zero]);
                    self.emit(Op::Select, &[none, zero, value])
                };
                self.write(instruction, &[value])?;
            }
            Code::Sel | Code::Usel => {
                let a = self.plain(instruction, Field::A, 0)?;
                let b = self.plain(instruction, Field::B, 0)?;
                let first = self.predicate(instruction, Field::PredicateIn);
                let value = self.emit(Op::Select, &[first, a, b]);
                self.write(instruction, &[value])?;
            }
            Code::Mov | Code::Umov => {
                let lanes = instruction.value(Field::Lanes);
                refuse(lanes.is_some_and(|lanes| lanes != 15))?;
                let value = self.plain(instruction, Field::B, 0)?;
                self.write(instruction, &[value])?;
            }
            Code::R2ur => {
                refuse(Self::writes(instruction, Field::PredicateOut))?;
                let value = self.plain(instruction, Field::A, 0)?;
                self.write(instruction, &[value])?;
            }
            Code::Flo | Code::Uflo => {
                refuse(Self::writes(instruction, Field::PredicateOut))?;
                let x = self.inverted(instruction, Field::B)?;
                let mut value = self.emit(Op::HighestBit { signed }, &[x]);
                if instruction.flag(Field::ShiftAmount) {
                    let last = self.number(31);
                    value = self.emit(Op::Sub, &[last, value]);
                }
                self.write(instruction, &[value])?;
            }
            Code::Brev | Code::Ubrev => {
                let x = self.plain(instruction, Field::B, 0)?;
                let value = self.emit(Op::Reverse, &[x]);
                self.write(instruction, &[value])?;
            }
            Code::Popc | Code::Upopc => {
                let x = self.inverted(instruction, Field::B)?;
                let value = self.emit(Op::CountOnes, &[x]);
                self.write(instruction, &[value])?;
            }
            Code::Plop3 | Code::Uplop3 => {
                let mut values = [self.truth(true); 3];
                let fields = [Field::PredicateIn, Field::PredicateIn2, Field::PredicateIn3];
                for (value, field) in values.iter_mut().zip(fields) {
                    *value = self.predicate(instruction, field);
                }
                let mut results = Vec::new();
                for field in [Field::Table, Field::Table2] {
                    let table = instruction.value(field).unwrap_or_default() as u8;
                    results.push(self.truth_table(table, values));
                }
                self.write_predicate(instruction, Field::PredicateOut, results[0]);
                self.write_predicate(instruction, Field::PredicateOut2, results[1]);
            }

            Code::S2r | Code::S2ur => {
                let input = match instruction.value(Field::Index) {
                    Some(axis @ 33..=35) => Input::Local((axis - 33) as u8),
                    Some(axis @ 37..=39) => Input::Group((axis - 37) as u8),
                    _ => return Err(unsupported()),
                };
                let value = self.emit(Op::Input(input), &[]);
                self.write(instruction, &[value])?;
            }
            // Special register 255 is zero.
            Code::Cs2r if instruction.value(Field::Index) == Some(255) => {
                let zero = self.number(0);
                let words = 1 + usize::from(instruction.flag(Field::Wide));
                self.write(instruction, &[zero, zero][..words])?;
            }
            Code::Ldc | Code::Uldc if instruction.has(Field::Constant) => {
                let values = self.load_constant(instruction)?;
                self.write(instruction, &values)?;
            }
            Code::Ldg | Code::Stg => {
                refuse(Self::writes(instruction, Field::PredicateOut))?;
                let address = self.address(instruction)?;
                let guard = self.guard;
                let (bytes, words) = match instruction.named(Field::Type) {
                    Some("U8" | "S8") => (1, 1),
                    Some("U16" | "S16") => (2, 1),
                    Some("B32") => (4, 1),
                    Some("B64") => (4, 2),
                    Some("B128") => (4, 4),
                    _ => return Err(unsupported()),
                };
                let signed = matches!(instruction.named(Field::Type), Some("S8" | "S16"));
                if instruction.op() == Code::Stg {
                    for word in 0..words {
                        let [low, high] = self.word_of(address, word);
                        let value = self.plain(instruction, Field::Data, word as u8)?;
                        self.emit(Op::Store { bytes }, &[low, high, guard, value]);
                    }
                } else {
                    let also = self.predicate(instruction, Field::PredicateIn);
                    let when = self.emit(Op::Both, &[guard, also]);
                    let mut values = Vec::new();
                    for word in 0..words {
                        let [low, high] = self.word_of(address, word);
                        values.push(self.emit(Op::Load { bytes, signed }, &[low, high, when]));
                    }
                    self.write(instruction, &values)?;
                }
            }
            _ => return Err(unsupported()),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
