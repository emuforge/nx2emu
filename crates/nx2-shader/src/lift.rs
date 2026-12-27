//! Machine code into the intermediate form: blocks from branches, and values from registers.

use crate::ir::{
    Atomic, Block, End, Function, Input, Op, Program, Reduction, Rounding, Space, Value, Vote,
};
use crate::isa::{self, Field, Instruction, Op as Code};
use crate::meeting::meet;
use crate::{Environment, Error, Stage};
use std::collections::{BTreeMap, BTreeSet};

/// Registers, uniform registers, predicates and uniform predicates in one row.
const UNIFORM: usize = 256;
const PREDICATES: usize = 320;
const UNIFORM_PREDICATES: usize = 328;
const STATE: usize = 336;
/// More instructions than any program has, so that a wrong address does not run on.
const LIMIT: usize = 1 << 17;

type State = Vec<Value>;

/// Where an instruction is: what is known of the registers that returns go by, as a number in [`Reached::links`], and
/// its offset. A function is there once for each place that it returns to.
type Site = (usize, u32);

/// Instructions without a branch between them, by where they start and end.
struct Range {
    start: Site,
    end: u32,
    /// In place of instructions: goes to one of a table's targets where the register has this value.
    case: Option<(isa::Value, u32)>,
}

/// What can be reached.
#[derive(Default)]
struct Reached {
    code: BTreeMap<Site, Instruction>,
    /// Where blocks start.
    starts: BTreeSet<Site>,
    /// For each number the registers that say where a return goes, as far as that is known.
    links: Vec<Links>,
    /// The registers that are followed for that.
    followed: BTreeSet<u8>,
    /// For each branch by a table: the register's possible values, and where each leads.
    tables: BTreeMap<Site, Vec<(u32, u32)>>,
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

/// Where a branch leads, or for a return and a table what the register is added to.
fn target(offset: u32, instruction: &Instruction) -> Result<u32, Error> {
    let distance = instruction.value(Field::Target).unwrap_or_default();
    u32::try_from(i64::from(offset) + 16 + distance)
        .ok()
        .filter(|target| target % 16 == 0)
        .ok_or_else(|| Error::Other(format!("the branch at {offset:#x} leaves the program")))
}

/// Registers with the offset that a return goes to.
type Links = BTreeMap<u8, u32>;

/// A call is a jump, and a return is one to a register. Some calls have no return and are only jumps.
impl Reached {
    fn number(&mut self, links: Links) -> usize {
        self.links.iter().position(|known| *known == links).unwrap_or_else(|| {
            self.links.push(links);
            self.links.len() - 1
        })
    }

    /// The number behind an instruction that does not jump.
    fn after(&mut self, at: usize, instruction: &Instruction) -> usize {
        let to = register(instruction, Field::Destination);
        let Some(to) = to.filter(|to| self.followed.contains(to)) else { return at };
        let mut links = self.links[at].clone();
        links.remove(&to);
        if instruction.guard().is_true() {
            let value = match instruction.source(Field::B).map(|source| source.value) {
                Some(isa::Value::Immediate(to)) if instruction.op() == Code::Mov => {
                    // Other numbers are no place of an instruction.
                    (to > 0 && to % 16 == 0 && to / 16 < LIMIT as u32).then_some(to)
                }
                _ => copied(instruction).and_then(|from| self.links[at].get(&from).copied()),
            };
            links.extend(value.map(|value| (to, value)));
        }
        self.number(links)
    }

    /// Where a return goes. The register is not followed on from there.
    fn back(&mut self, at: usize, instruction: &Instruction) -> Option<Site> {
        let mut links = self.links[at].clone();
        let to = links.remove(&register(instruction, Field::A)?)?;
        Some((self.number(links), to))
    }
}

fn register(instruction: &Instruction, field: Field) -> Option<u8> {
    match instruction.source(field)?.value {
        isa::Value::Register(number) => (number != 255).then_some(number),
        _ => None,
    }
}

/// The register whose value an instruction hands on.
fn copied(instruction: &Instruction) -> Option<u8> {
    let is_zero = |field| {
        instruction.source(field).is_some_and(|source| source.value == isa::Value::Register(255))
    };
    match instruction.op() {
        Code::Mov => register(instruction, Field::B),
        Code::Imad if is_zero(Field::A) && is_zero(Field::B) => register(instruction, Field::C),
        _ => None,
    }
}

/// The targets of a branch by a register. They are in a constant buffer, and the index was limited before the table was
/// read: `IMNMX.U32`, a shift by 2, `LDC` and `BRX`, with other instructions between them.
fn table(
    environment: &mut dyn Environment,
    reached: &Reached,
    (calls, offset): Site,
    instruction: &Instruction,
) -> Option<Vec<(u32, u32)>> {
    let mut at = offset;
    let mut writer = |register: isa::Value| {
        for _ in 0..64 {
            if reached.starts.contains(&(calls, at)) && at != offset {
                return None;
            }
            at = at.checked_sub(16)?;
            let found = reached.code.get(&(calls, at))?;
            if found.source(Field::Destination).is_some_and(|source| source.value == register) {
                return found.guard().is_true().then_some(*found);
            }
        }
        None
    };
    let value = |instruction: &Instruction, field| Some(instruction.source(field)?.value);
    let load = writer(value(instruction, Field::A)?)?;
    let isa::Value::Constant { bank, offset: start } = value(&load, Field::Constant)? else {
        return None;
    };
    let mode = load.value(Field::Mode).unwrap_or_default();
    if !matches!(load.op(), Code::Ldc | Code::Uldc)
        || load.named(Field::Type) != Some("B32")
        || mode != 0
    {
        return None;
    }
    let shift = writer(value(&load, Field::A)?)?;
    let (four, two) = (isa::Value::Immediate(4), isa::Value::Immediate(2));
    let zero = |value| matches!(value, Some(isa::Value::Register(255) | isa::Value::Uniform(63)));
    let by_four = match shift.op() {
        Code::Shf | Code::Ushf => {
            value(&shift, Field::B)? == two && !shift.flag(Field::Right) && !shift.flag(Field::High)
        }
        Code::Imad | Code::Uimad => {
            value(&shift, Field::B)? == four && zero(value(&shift, Field::C))
        }
        _ => false,
    };
    let limit = writer(value(&shift, Field::A)?)?;
    let last = if limit.op() == Code::Imnmx {
        let isa::Value::Immediate(last) = value(&limit, Field::B)? else { return None };
        let least = limit.predicate(Field::PredicateIn).is_some_and(isa::Predicate::is_true);
        let unsigned = limit.named(Field::Signed) == Some("U32");
        if !least || !unsigned {
            return None;
        }
        last
    } else if matches!(limit.op(), Code::Usel | Code::Sel) {
        // Uniform UISETP.U32 + USEL clamp pattern (e.g. `USEL URd, URa, imm, UP0`).
        match (value(&limit, Field::A)?, value(&limit, Field::B)?) {
            (_, isa::Value::Immediate(last)) | (isa::Value::Immediate(last), _) => last,
            _ => return None,
        }
    } else {
        return None;
    };
    if !by_four || last > 1024 {
        return None;
    }
    let base = i64::from(offset) + 16 + instruction.value(Field::Target).unwrap_or_default();
    let start = i32::from(start as i16);
    let mut found: Vec<(u32, u32)> = Vec::new();
    for entry in 0..=last {
        let cbuf_offset = u32::try_from(start + 4 * entry as i32).ok()?;
        let value = environment.constant(bank.into(), cbuf_offset)?;
        let to = u32::try_from(base + i64::from(value as i32)).ok().filter(|to| to % 16 == 0)?;
        if !found.contains(&(value, to)) {
            found.push((value, to));
        }
    }
    Some(found)
}

/// Symbolically verifies a bounded uniform prologue before a `BPT` trap (port (upstream reference)
/// `frontend/ampere/trap_guards.h::VerifyTrapGuards`). Returns `true` only if the trap at
/// `trap_offset` is proven unreachable for the current constant buffer values.
fn verify_trap_guards(environment: &mut dyn Environment, trap_offset: u32) -> bool {
    let prefix_len = (trap_offset / 16) as usize + 1;
    if prefix_len > 256 {
        return false;
    }
    let mut prefix = Vec::with_capacity(prefix_len);
    for idx in 0..prefix_len {
        let Some(bits) = environment.instruction((idx * 16) as u32) else {
            return false;
        };
        prefix.push([bits as u32, (bits >> 32) as u32, (bits >> 64) as u32, (bits >> 96) as u32]);
    }
    let bits_at = |w: &[u32; 4], start: u32, len: u32| -> u32 {
        let lo = u128::from(w[0])
            | (u128::from(w[1]) << 32)
            | (u128::from(w[2]) << 64)
            | (u128::from(w[3]) << 96);
        ((lo >> start) & ((1_u128 << len) - 1)) as u32
    };
    let mut regs: [Option<u32>; 256] = [None; 256];
    let mut preds: [Option<bool>; 8] = [None; 8];
    regs[255] = Some(0);
    preds[7] = Some(true);
    let pred = |preds: &[Option<bool>; 8], code: u32| -> Option<bool> {
        let val = preds[(code & 7) as usize]?;
        Some(val != ((code & 8) != 0))
    };
    let mut pc = 0_usize;
    for _ in 0..256 {
        if pc >= prefix.len() {
            return true;
        }
        let insn = &prefix[pc];
        let op = bits_at(insn, 0, 12);
        let dest = bits_at(insn, 16, 8) as usize;
        let Some(execute) = pred(&preds, bits_at(insn, 12, 4)) else {
            return false;
        };
        if !execute {
            pc += 1;
            continue;
        }
        let negated_cbuf = op == 0x624 && bits_at(insn, 63, 1) != 0;
        let mut read_cbuf = || -> Option<u32> {
            let off = bits_at(insn, 38, 16);
            if bits_at(insn, 59, 4) != 0
                || (bits_at(insn, 63, 1) != 0 && !negated_cbuf)
                || !off.is_multiple_of(4)
            {
                return None;
            }
            environment.constant(bits_at(insn, 54, 5), off)
        };
        let mut operand = |which: u32| -> Option<u32> {
            if which == 0 {
                return regs[bits_at(insn, 24, 8) as usize];
            }
            match bits_at(insn, 9, 3) {
                1 => regs[bits_at(insn, 32, 8) as usize],
                4 => Some(insn[1]),
                5 => read_cbuf(),
                _ => None,
            }
        };
        if op == 0x95c {
            return false;
        }
        if op == 0x947 {
            if (insn[0] & 0xffff_0000) != 0 || insn[2] != 0x0380_0000 || (insn[1] as i32) % 16 != 0
            {
                return false;
            }
            let target = pc as i64 + 1 + i64::from(insn[1] as i32) / 16;
            if target <= pc as i64 {
                return false;
            }
            if target >= prefix.len() as i64 {
                return true;
            }
            pc = target as usize;
            continue;
        }
        if op == 0x388 {
            if insn[2] != 0 {
                return false;
            }
            pc += 1;
            continue;
        }
        let value = if matches!(op, 0x624 | 0x424 | 0x224) {
            if bits_at(insn, 24, 8) != 255 || bits_at(insn, 64, 8) != 255 || insn[2] != 0x078e_00ff
            {
                return false;
            }
            if op == 0x624 {
                read_cbuf().map(|v| if negated_cbuf { 0_u32.wrapping_sub(v) } else { v })
            } else if op == 0x424 {
                Some(insn[1])
            } else {
                regs[bits_at(insn, 32, 8) as usize]
            }
        } else if matches!(op, 0x207 | 0x807) {
            if (insn[2] & !0x0780_0000) != 0 {
                return false;
            }
            let Some(sel) = pred(&preds, bits_at(insn, 87, 4)) else { return false };
            if sel { operand(0) } else { operand(1) }
        } else if matches!(op, 0x212 | 0x812 | 0xa12) {
            if (insn[2] & !0xffff) != 0x078e_0000
                || (op != 0x812 && bits_at(insn, 62, 2) != 0)
                || (op == 0x212 && (insn[1] & !0xff) != 0)
            {
                return false;
            }
            let (Some(a), Some(b), Some(c)) =
                (operand(0), operand(1), regs[bits_at(insn, 64, 8) as usize])
            else {
                return false;
            };
            let lut = bits_at(insn, 72, 8);
            let mut res = 0_u32;
            for bit in 0..32 {
                let idx = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1);
                res |= ((lut >> idx) & 1) << bit;
            }
            Some(res)
        } else if matches!(op, 0x210 | 0x810 | 0xa10) {
            if insn[2] != 0x07ff_e0ff || (op != 0x810 && bits_at(insn, 62, 2) != 0) {
                return false;
            }
            let (Some(a), Some(b)) = (operand(0), operand(1)) else { return false };
            Some(a.wrapping_add(b))
        } else if matches!(op, 0x20c | 0x80c | 0xa0c) {
            if (insn[2] & !0x078e_7e00) != 0x0070_0070
                || bits_at(insn, 74, 2) > 2
                || (op != 0x80c && bits_at(insn, 62, 2) != 0)
                || (op == 0x20c && (insn[1] & !0xff) != 0)
            {
                return false;
            }
            let (Some(a), Some(b), Some(cond)) =
                (operand(0), operand(1), pred(&preds, bits_at(insn, 87, 4)))
            else {
                return false;
            };
            let signed_cmp = bits_at(insn, 73, 1) != 0;
            let less = if signed_cmp { (a as i32) < (b as i32) } else { a < b };
            let equal = a == b;
            let cmp = match bits_at(insn, 76, 3) {
                0 => false,
                1 => less,
                2 => equal,
                3 => less || equal,
                4 => !less && !equal,
                5 => !equal,
                6 => !less,
                _ => true,
            };
            let combine = bits_at(insn, 74, 2);
            let target = bits_at(insn, 81, 3) as usize;
            if target != 7 {
                preds[target] = Some(match combine {
                    0 => cmp && cond,
                    1 => cmp || cond,
                    _ => cmp != cond,
                });
            }
            pc += 1;
            continue;
        } else {
            return false;
        };
        let Some(value) = value else {
            return false;
        };
        if dest != 255 {
            regs[dest] = Some(value);
        }
        pc += 1;
    }
    false
}

/// Everything that can be reached from the entry, and where blocks start.
fn discover(environment: &mut dyn Environment) -> Result<Reached, Error> {
    let mut followed = BTreeSet::new();
    loop {
        let before = followed.len();
        match walk(environment, &mut followed) {
            Ok(Some(reached)) => return Ok(reached),
            Err(error) if followed.len() == before => return Err(error),
            _ => {}
        }
    }
}

/// The same, with the registers that are followed for returns. Without a result, it has found more of them.
fn walk(
    environment: &mut dyn Environment,
    followed: &mut BTreeSet<u8>,
) -> Result<Option<Reached>, Error> {
    let mut reached = Reached {
        starts: BTreeSet::from([(0, 0)]),
        links: vec![Links::new()],
        followed: followed.clone(),
        ..Reached::default()
    };
    let mut work = vec![(0, 0)];
    while let Some((calls, mut offset)) = work.pop() {
        while !reached.code.contains_key(&(calls, offset)) {
            let bits = environment
                .instruction(offset)
                .filter(|_| reached.code.len() < LIMIT)
                .ok_or_else(|| Error::Other(format!("the program runs on at {offset:#x}")))?;
            let instruction = isa::decode(bits).map_err(|error| Error::Instruction {
                offset,
                bits,
                name: error.name,
                unknown: error.unknown,
            })?;
            let site = (calls, offset);
            reached.code.insert(site, instruction);
            let mut targets = Vec::new();
            match instruction.op() {
                // BRA.DIV never branches in converged execution (no-op); BRA.CONV always converges.
                Code::Bra if instruction.name() == "BRA.DIV" => {
                    offset += 16;
                    continue;
                }
                Code::Bra => {
                    targets.push((calls, target(offset, &instruction)?));
                }
                Code::Bpt => {
                    if !verify_trap_guards(environment, offset) {
                        return Err(unsupported(offset, &instruction));
                    }
                    offset += 16;
                    continue;
                }
                Code::Call => targets.push((calls, target(offset, &instruction)?)),
                Code::Ret => {
                    let Some(back) = reached.back(calls, &instruction) else {
                        let before = followed.len();
                        followed.extend(register(&instruction, Field::A));
                        if followed.len() == before {
                            // Its value may come from other registers.
                            let writes = |to: &Instruction| {
                                register(to, Field::Destination)
                                    .is_some_and(|to| reached.followed.contains(&to))
                            };
                            let writers = reached.code.values().filter(|to| writes(to));
                            followed.extend(writers.filter_map(copied));
                        }
                        if followed.len() > before {
                            return Ok(None);
                        }
                        let text = format!("where the return at {offset:#x} goes is not known");
                        return Err(Error::Other(text));
                    };
                    targets.push(back);
                }
                Code::Brx => {
                    let table = table(environment, &reached, site, &instruction)
                        .ok_or_else(|| unsupported(offset, &instruction))?;
                    targets.extend(table.iter().map(|&(_, to)| (calls, to)));
                    reached.tables.insert(site, table);
                }
                Code::Exit => {}
                _ => {
                    offset += 16;
                    let after = reached.after(calls, &instruction);
                    if after != calls {
                        reached.starts.extend([(calls, offset), (after, offset)]);
                        work.push((after, offset));
                        break;
                    }
                    continue;
                }
            }
            reached.starts.extend(&targets);
            work.extend(targets);
            offset += 16;
            reached.starts.insert((calls, offset));
            if always(&instruction) {
                break;
            }
        }
    }
    Ok(Some(reached))
}

/// Reads a program from its entry. `exact` is [`crate::HostProfile::exact_floats`].
pub fn lift(
    stage: Stage,
    environment: &mut dyn Environment,
    exact: bool,
) -> Result<Program, Error> {
    let mut reached = discover(environment)?;
    let mut ranges: Vec<Range> = Vec::new();
    for &site @ (calls, offset) in reached.code.keys() {
        match ranges.last_mut() {
            Some(range)
                if (range.start.0, range.end) == site && !reached.starts.contains(&site) =>
            {
                range.end += 16;
            }
            _ => ranges.push(Range { start: (calls, offset), end: offset + 16, case: None }),
        }
    }
    let by_start: BTreeMap<Site, usize> =
        ranges.iter().enumerate().map(|(at, range)| (range.start, at)).collect();

    // Where each range goes: when its branch is taken, and when it is not. `None` is the end of the program.
    let mut ways: Vec<(Option<usize>, Option<usize>)> = Vec::new();
    let mut cases = Vec::new();
    for range in &ranges {
        let calls = range.start.0;
        let site = (calls, range.end - 16);
        let instruction = reached.code[&site];
        let instruction = &instruction;
        let after = match instruction.op() {
            Code::Bra | Code::Call | Code::Ret | Code::Brx | Code::Exit => calls,
            _ => reached.after(calls, instruction),
        };
        let next = by_start.get(&(after, range.end)).copied();
        let taken = match instruction.op() {
            Code::Bra if instruction.name() == "BRA.DIV" => next,
            Code::Bra | Code::Call => Some(by_start[&(calls, target(site.1, instruction)?)]),
            Code::Ret => reached.back(calls, instruction).map(|to| by_start[&to]),
            Code::Brx => {
                let register = instruction.source(Field::A).expect("it has one").value;
                let first = ranges.len() + cases.len();
                for &(value, to) in &reached.tables[&site] {
                    cases.push((calls, register, value, by_start[&(calls, to)]));
                }
                let last = cases.last_mut().expect("a table has an entry");
                // The last one is what is left, and is not asked for.
                last.1 = isa::Value::Register(255);
                Some(first)
            }
            Code::Exit => None,
            _ => next,
        };
        ways.push((taken, if always(instruction) { taken } else { next }));
    }
    for (calls, register, value, to) in cases {
        let last = register == isa::Value::Register(255);
        ways.push((Some(to), Some(if last { to } else { ranges.len() + 1 })));
        ranges.push(Range { start: (calls, 0), end: 0, case: Some((register, value)) });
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
        stage,
        header: *environment.header(),
        exact,
        unsaid: Vec::new(),
        directed: Vec::new(),
        pending_textures: Vec::new(),
        pending_images: Vec::new(),
        pending_offsets: Vec::new(),
        uses_ldgsts: false,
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
    // Returns: where they are, the register that says where to, and what it has to be.
    let mut returns = Vec::new();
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
        let Range { start, end, case } = ranges[range];
        let mut condition = case.and_then(|(register, value)| {
            let register = lift.register(register, 0)?;
            let value = lift.number(value);
            Some(lift.emit(Op::Equal, &[register, value]))
        });
        for (&(_, offset), instruction) in reached.code.range(start..(start.0, end)) {
            lift.offset = offset;
            if instruction.op() == Code::Bra && instruction.name() == "BRA.DIV" {
                continue;
            }
            if matches!(
                instruction.op(),
                Code::Bra | Code::Exit | Code::Brx | Code::Call | Code::Ret
            ) {
                let taken = lift.taken(instruction);
                condition = Some(taken);
                if instruction.op() == Code::Exit && stage == Stage::Fragment {
                    lift.colors(taken);
                }
                if instruction.op() == Code::Ret {
                    let link = register(instruction, Field::A);
                    let to = link.and_then(|link| reached.links[start.0].get(&link).copied());
                    let base = target(offset, instruction)?;
                    let value = lift.plain(instruction, Field::A, 0)?;
                    returns.push((offset, value, to.unwrap_or_default().wrapping_sub(base)));
                }
            } else {
                lift.instruction(instruction, environment)?;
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
    for (offset, value, expected) in returns {
        if !is_always(&lift.program, value, expected) {
            let text = format!("the return at {offset:#x} may go elsewhere than it seemed");
            return Err(Error::Other(text));
        }
    }
    lift.resolve_pending(environment)?;
    lift.program.eliminate_dead_code();
    lift.round_simply();
    lift.settle_denormals();
    if matches!(stage, Stage::Compute | Stage::Task | Stage::Mesh) {
        meet(&mut lift.program);
    }
    Ok(lift.program)
}

/// Whether a value is this number, however it is reached.
fn is_always(program: &Program, value: Value, expected: u32) -> bool {
    let mut seen = vec![value];
    let mut next = 0;
    while let Some(&value) = seen.get(next) {
        next += 1;
        match program.op(value) {
            Op::Const(number) if number == expected => {}
            Op::Phi { .. } => {
                for &argument in program.arguments(value) {
                    if !seen.contains(&argument) {
                        seen.push(argument);
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

struct Lift {
    program: Program,
    block: usize,
    state: State,
    offset: u32,
    /// Whether the instruction runs. It is read once, as an instruction can write its own guard.
    guard: Value,
    stage: Stage,
    header: [u32; 32],
    exact: bool,
    /// Operations on floats for which nothing says whether they flush denormals.
    unsaid: Vec<Value>,
    /// Results with a directed rounding, and instructions outside of the program that round them to the nearest.
    directed: Vec<(Value, Value)>,
    /// Deferred texture handle resolutions (for loop-invariant phis).
    pending_textures: Vec<textures::PendingTexture>,
    /// Deferred image handle resolutions (for loop-invariant phis).
    pending_images: Vec<textures::PendingImage>,
    /// Deferred packed texel offset resolutions (for loop-invariant phis).
    pending_offsets: Vec<textures::PendingOffset>,
    /// Whether the program has emitted `LDGSTS` copies (so `DEPBAR SB0` emits a workgroup fence).
    uses_ldgsts: bool,
}

impl Lift {
    /// An operation on floats that flushes denormals when the program's other instructions do.
    fn follow(&mut self, op: Op, arguments: &[Value]) -> Value {
        let value = self.emit(op, arguments);
        if value.index() + 1 == self.program.instructions.len() {
            self.unsaid.push(value);
        }
        value
    }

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

    /// What an atomic instruction does, but for those that compare.
    fn atomic(instruction: &Instruction) -> Option<Atomic> {
        let signed = match instruction.named(Field::Type)? {
            "U32" => false,
            "S32" => true,
            "F32" if instruction.named(Field::Operation) == Some("ADD") => {
                return Some(Atomic::FloatAdd);
            }
            _ => return None,
        };
        Some(match instruction.named(Field::Operation)? {
            "ADD" => Atomic::Add,
            "MIN" => Atomic::Min { signed },
            "MAX" => Atomic::Max { signed },
            "INC" => Atomic::Increment,
            "DEC" => Atomic::Decrement,
            "AND" => Atomic::And,
            "OR" => Atomic::Or,
            "XOR" => Atomic::Xor,
            "EXCH" => Atomic::Exchange,
            _ => return None,
        })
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

    /// Loads `bytes` (1, 2, or 4) from an Ampere bindless constant buffer descriptor `cx[URn][off]`.
    /// `URn..URn+1` packs `(gpu_va >> 4)` in bits 0..44 (49-bit GPU VA).
    fn load_bindless_cbuf(
        &mut self,
        instruction: &Instruction,
        handle: u8,
        byte_offset: Value,
        bytes: u8,
        signed: bool,
    ) -> Result<Value, Error> {
        if handle >= 63 || !handle.is_multiple_of(2) {
            return Err(unsupported(self.offset, instruction));
        }
        let ur_lo = self
            .register(isa::Value::Uniform(handle), 0)
            .ok_or_else(|| unsupported(self.offset, instruction))?;
        let ur_hi = self
            .register(isa::Value::Uniform(handle + 1), 0)
            .ok_or_else(|| unsupported(self.offset, instruction))?;
        let hi_masked = self.with(Op::And, ur_hi, 0x1fff);
        let hi_shifted = self.with(Op::ShiftLeft, hi_masked, 4);
        let lo_top = self.with(Op::ShiftRight { signed: false }, ur_lo, 28);
        let base_hi = self.emit(Op::Or, &[hi_shifted, lo_top]);
        let base_lo = self.with(Op::ShiftLeft, ur_lo, 4);
        let addr_lo = self.emit(Op::Add, &[base_lo, byte_offset]);
        let carry = self.emit(Op::Less { signed: false }, &[addr_lo, byte_offset]);
        let carry = self.one_if(carry);
        let addr_hi = self.emit(Op::Add, &[base_hi, carry]);
        Ok(self.emit(
            Op::Load { space: Space::Global, bytes, signed },
            &[addr_lo, addr_hi, self.guard],
        ))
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
            isa::Value::Bindless { handle, offset } if offset % 4 == 0 => {
                let off = self.number(u32::from(offset) + 4 * u32::from(more));
                self.load_bindless_cbuf(instruction, handle, off, 4, false)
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
        Ok(self.compare(instruction, a, b, flush))
    }

    fn compare(&mut self, instruction: &Instruction, a: Value, b: Value, flush: bool) -> Value {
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
        if or_nan { self.emit(Op::Either, &[value, nan]) } else { value }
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

    /// The address of an access: a register or a pair, a uniform register or a pair, and an offset.
    fn address(&mut self, instruction: &Instruction) -> Result<[Value; 2], Error> {
        let mut low = self.plain(instruction, Field::A, 0)?;
        let scale = match instruction.named(Field::Stride) {
            Some("X4") => 2,
            Some("X8") => 3,
            Some("X16") => 4,
            _ => 0,
        };
        let scale = self.number(scale);
        low = self.emit(Op::ShiftLeft, &[low, scale]);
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
        let place = if instruction.has(Field::A) {
            let index = self.plain(instruction, Field::A, 0)?;
            let disp = self.number(i32::from(offset as i16) as u32);
            self.emit(Op::Add, &[index, disp])
        } else {
            self.number(offset.into())
        };
        let load = Op::LoadConstant { bank };
        let words = match instruction.named(Field::Type) {
            Some("B32") => 1,
            Some("B64") => 2,
            Some("B128") => 4,
            Some(small @ ("U8" | "S8" | "U16" | "S16")) => {
                let bits = if small.ends_with("16") { 16 } else { 8 };
                let word = self.emit(load, &[place]);
                let (eight, last) =
                    (self.number(8), self.number(32 / bits * (bits / 8) - bits / 8));
                let byte = self.emit(Op::And, &[place, last]);
                let by = self.emit(Op::Mul, &[byte, eight]);
                let value = self.emit(Op::ShiftRight { signed: false }, &[word, by]);
                return Ok(vec![self.extend(value, bits, small.starts_with('S'))]);
            }
            _ => return Err(unsupported(self.offset, instruction)),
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

    fn instruction(
        &mut self,
        instruction: &Instruction,
        environment: &mut dyn Environment,
    ) -> Result<(), Error> {
        let offset = self.offset;
        let unsupported = || unsupported(offset, instruction);
        let refuse = |bad: bool| if bad { Err(unsupported()) } else { Ok(()) };
        if matches!(instruction.op(), Code::BmovState | Code::Bpt) {
            return Ok(());
        }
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
                let a = self.float(instruction, Field::A)?;
                let b = self.float(instruction, Field::B)?;
                let value = self.sum_rounded(a, b, Self::rounding(instruction), flush);
                let value = self.saturate(instruction, value);
                self.write(instruction, &[value])?;
            }
            Code::Fmul | Code::Ffma => {
                let scaled = instruction.named(Field::Scale).is_some_and(|name| !name.is_empty());
                let fused = instruction.op() == Code::Ffma;
                refuse(!nearest && scaled)?;
                // With DNZ zero times anything is zero, and denormals count as zero.
                let zero_wins = instruction.flag(Field::ZeroWins);
                let flush = flush || zero_wins;
                let mut a = self.float(instruction, Field::A)?;
                let b = self.float(instruction, Field::B)?;
                if scaled {
                    let scale = match instruction.named(Field::Scale) {
                        Some("D2") => 0.5_f32,
                        Some("D4") => 0.25,
                        Some("D8") => 0.125,
                        Some("M2") => 2.0,
                        Some("M4") => 4.0,
                        Some("M8") => 8.0,
                        _ => return Err(unsupported()),
                    };
                    // As in the upstream reference. Only a first factor at the end of what a float can hold tells it from scaling last.
                    a = self.with(Op::FloatMul { flush }, a, scale.to_bits());
                }
                let zero = self.number(0);
                let c = if fused { self.float(instruction, Field::C)? } else { zero };
                let mut value = if fused {
                    self.fused_rounded([a, b, c], Self::rounding(instruction), flush)
                } else {
                    self.product_rounded(a, b, Self::rounding(instruction), flush)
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
                // A guess: nothing here shows what the console does with a denormal.
                let op = Op::FloatFunction { function, flush: false };
                let value = self.follow(op, &[x]);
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
                let is_short = instruction.named(Field::Format) == Some("TO_16");
                refuse(is_short && signed)?;
                refuse(!is_short && instruction.named(Field::Format) != Some("TO_32"))?;
                let x = match instruction.named(Field::SourceFormat) {
                    Some("FROM_F32") => self.float(instruction, Field::B)?,
                    Some("FROM_F16") => self.half(instruction, Field::B, 0, flush)?,
                    _ => return Err(unsupported()),
                };
                let op = Op::FloatRound { to: Self::rounding(instruction), flush };
                let whole = self.emit(op, &[x]);
                let mut value = self.emit(Op::ToInteger { signed }, &[whole]);
                if is_short {
                    let limit = self.number(0xffff);
                    let fits = self.emit(Op::Less { signed: false }, &[value, limit]);
                    value = self.emit(Op::Select, &[fits, value, limit]);
                }
                self.write(instruction, &[value])?;
            }
            Code::I2f => {
                let mut x = self.plain(instruction, Field::B, 0)?;
                let bits = match instruction.named(Field::SourceFormat) {
                    Some("FROM_32") => 32,
                    Some("FROM_16") => 16,
                    Some("FROM_8") => 8,
                    _ => return Err(unsupported()),
                };
                // The part is the number of the byte or the half. after the reference.
                let part = instruction.source(Field::B).map_or(0, |source| u32::from(source.part));
                refuse(part >= 32 / bits)?;
                if bits < 32 {
                    let by = self.number(part * bits);
                    x = self.emit(Op::ShiftRight { signed: false }, &[x, by]);
                    x = self.extend(x, bits, signed);
                }
                let rounding = Self::rounding(instruction);
                let value = match instruction.named(Field::Format) {
                    Some("TO_F32") => self.whole_rounded(x, signed, rounding),
                    // What a 32-bit float cannot hold is too large for one of 16 bits.
                    Some("TO_F16") if nearest => {
                        let value = self.emit(Op::ToFloat { signed }, &[x]);
                        self.pack(value, Rounding::Even)
                    }
                    _ => return Err(unsupported()),
                };
                self.write(instruction, &[value])?;
            }
            Code::F2f => {
                let from_half = instruction.named(Field::SourceFormat) == Some("FROM_F16");
                refuse(!from_half && instruction.named(Field::SourceFormat) != Some("FROM_F32"))?;
                let x = if from_half {
                    self.half(instruction, Field::B, 0, flush)?
                } else {
                    self.float(instruction, Field::B)?
                };
                let value = match instruction.named(Field::Format) {
                    Some("TO_F16") => {
                        let value = self.flushed(x, flush);
                        self.pack(value, Self::rounding(instruction))
                    }
                    Some("TO_F32") => self.flushed(x, flush),
                    _ => return Err(unsupported()),
                };
                self.write(instruction, &[value])?;
            }
            Code::F2fp => {
                refuse(instruction.flag(Field::High))?;
                let to = Self::rounding(instruction);
                let value =
                    if !self.exact && to == Rounding::Even && !instruction.flag(Field::Merge) {
                        let a = self.float(instruction, Field::A)?;
                        let b = self.float(instruction, Field::B)?;
                        self.emit(Op::PackHalf2, &[b, a])
                    } else {
                        let high = if instruction.flag(Field::Merge) {
                            let c = self.plain(instruction, Field::C, 0)?;
                            self.with(Op::And, c, 0xffff)
                        } else {
                            let a = self.float(instruction, Field::A)?;
                            self.pack(a, to)
                        };
                        let high = self.with(Op::ShiftLeft, high, 16);
                        let low = self.float(instruction, Field::B)?;
                        let low = self.pack(low, to);
                        self.emit(Op::Or, &[high, low])
                    };
                self.write(instruction, &[value])?;
            }
            Code::F2ip => {
                refuse(instruction.named(Field::Type) != Some("U8"))?;
                let c_zero = matches!(
                    instruction.source(Field::C).map(|source| source.value),
                    Some(isa::Value::Register(255))
                );
                refuse(!c_zero)?;
                let to = Self::rounding(instruction);
                let zero = self.number(0);
                let max_u8 = self.number(255.0_f32.to_bits());
                let to_u8 = |this: &mut Self, x: Value| {
                    let ordered = this.emit(Op::FloatEqual { flush }, &[x, x]);
                    let clean = this.emit(Op::Select, &[ordered, x, zero]);
                    let clamped = this.emit(Op::FloatMax { flush }, &[clean, zero]);
                    let clamped = this.emit(Op::FloatMin { flush }, &[clamped, max_u8]);
                    let whole = this.emit(Op::FloatRound { to, flush }, &[clamped]);
                    this.emit(Op::ToInteger { signed: false }, &[whole])
                };
                let b = self.float(instruction, Field::B)?;
                let low = to_u8(self, b);
                let a_zero = matches!(
                    instruction.source(Field::A).map(|source| source.value),
                    Some(isa::Value::Register(255))
                );
                let value = if a_zero {
                    low
                } else {
                    let a = self.float(instruction, Field::A)?;
                    let high = to_u8(self, a);
                    let high = self.with(Op::ShiftLeft, high, 8);
                    self.emit(Op::Or, &[high, low])
                };
                self.write(instruction, &[value])?;
            }
            Code::Hadd2 | Code::Hmul2 | Code::Hfma2 | Code::Hmnmx2 => self.halves(instruction)?,
            Code::Hset2 => self.set_halves(instruction)?,
            Code::Hsetp2 => self.compare_halves(instruction)?,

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
                // `SX32`: the word above A is A's sign, and not C.
                let is_signed = instruction.flag(Field::Signed);
                refuse(is_signed && !instruction.flag(Field::High))?;
                let extended = instruction.flag(Field::Extended);
                let a = self.plain(instruction, Field::A, 0)?;
                let b = self.plain(instruction, Field::B, 0)?;
                let by = instruction.value(Field::Shift).unwrap_or_default() as u32;
                let amount = self.number(by);
                let shifted = if instruction.flag(Field::High) {
                    let high = if is_signed {
                        self.with(Op::ShiftRight { signed: true }, a, 31)
                    } else {
                        self.plain(instruction, Field::C, 0)?
                    };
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
                refuse(Self::writes(instruction, Field::PredicateOut))?;
                let a = self.plain(instruction, Field::A, 0)?;
                let b = self.plain(instruction, Field::B, 0)?;
                let mut c = self.plain(instruction, Field::C, 0)?;
                let mut product = self.emit(Op::Mul, &[a, b]);
                let mut op = if negated(Field::C) { Op::Sub } else { Op::Add };
                if instruction.flag(Field::Extended) {
                    // The upper word of a sum: C is inverted and not negated, and the carry comes in.
                    if negated(Field::C) {
                        c = self.with(Op::Xor, c, u32::MAX);
                    }
                    let carry = self.predicate(instruction, Field::PredicateIn);
                    let carry = self.one_if(carry);
                    product = self.emit(Op::Add, &[product, carry]);
                    op = Op::Add;
                }
                let value = self.emit(op, &[product, c]);
                self.write(instruction, &[value])?;
            }
            Code::P2r | Code::R2p | Code::Up2ur => {
                let is_uniform = instruction.op() == Code::Up2ur;
                let first = if is_uniform { UNIFORM_PREDICATES } else { PREDICATES };
                let mask = instruction.value(Field::Mask).unwrap_or_default() as u32;
                let shift = instruction.value(Field::Byte).unwrap_or_default() as u32 * 8;
                refuse(mask > 0x7f)?;
                let mut word = self.plain(instruction, Field::A, 0)?;
                let named = (0..7).filter(|index| mask >> index & 1 == 1);
                if instruction.op() == Code::R2p {
                    let mut values = Vec::new();
                    for index in named {
                        let bit = self.with(Op::And, word, 1 << (index + shift));
                        let none = self.with(Op::Equal, bit, 0);
                        values.push((index, self.emit(Op::Invert, &[none])));
                    }
                    for (index, value) in values {
                        self.set(PREDICATES + index as usize, value);
                    }
                } else {
                    word = self.with(Op::And, word, !(mask << shift));
                    for index in named {
                        let predicate = self.state[first + index as usize];
                        let (bit, none) = (self.number(1 << (index + shift)), self.number(0));
                        let bit = self.emit(Op::Select, &[predicate, bit, none]);
                        word = self.emit(Op::Or, &[word, bit]);
                    }
                    self.write(instruction, &[word])?;
                }
            }
            Code::ImadWide | Code::UimadWide | Code::ImadHigh => {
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
                let both = [sum, high];
                let from = usize::from(instruction.op() == Code::ImadHigh);
                self.write(instruction, &both[from..])?;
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
                let value = self.plain(instruction, Field::B, 0)?;
                if let Some(lanes) = lanes.filter(|&lanes| lanes != 15) {
                    let quad_lane = if self.stage == Stage::Fragment {
                        self.emit(Op::Input(Input::Quad), &[])
                    } else {
                        let lane = self.emit(Op::Input(Input::Lane), &[]);
                        self.with(Op::And, lane, 3)
                    };
                    let mask = self.number(lanes as u32);
                    let bit = self.emit(Op::ShiftRight { signed: false }, &[mask, quad_lane]);
                    let bit = self.with(Op::And, bit, 1);
                    let zero = self.number(0);
                    let is_zero = self.emit(Op::Equal, &[bit, zero]);
                    let in_lane = self.emit(Op::Invert, &[is_zero]);
                    let saved = self.guard;
                    self.guard = self.emit(Op::Both, &[saved, in_lane]);
                    let res = self.write(instruction, &[value]);
                    self.guard = saved;
                    res?;
                } else {
                    self.write(instruction, &[value])?;
                }
            }
            Code::R2ur => {
                refuse(Self::writes(instruction, Field::PredicateOut))?;
                let value = self.plain(instruction, Field::A, 0)?;
                let yes = self.truth(true);
                let zero = self.number(0);
                // Broadcast Ra from the lowest active lane satisfying the execution guard into
                // every lane's uniform register (matching hardware and the upstream reference lower_to_maxwell).
                let ballot = self.emit(Op::Ballot, &[self.guard, yes]);
                let neg = self.emit(Op::Sub, &[zero, ballot]);
                let isolated = self.emit(Op::And, &[ballot, neg]);
                let first_lane = self.emit(Op::HighestBit { signed: false }, &[isolated]);
                if instruction.guard().is_true() {
                    let broadcast = self.emit(Op::Shuffle, &[value, first_lane, yes]);
                    self.write(instruction, &[broadcast])?;
                } else {
                    let none = self.emit(Op::Equal, &[ballot, zero]);
                    let any = self.emit(Op::Invert, &[none]);
                    let safe_lane = self.emit(Op::Select, &[any, first_lane, zero]);
                    let broadcast = self.emit(Op::Shuffle, &[value, safe_lane, any]);
                    let saved_guard = self.guard;
                    self.guard = any;
                    self.write(instruction, &[broadcast])?;
                    self.guard = saved_guard;
                }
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
                let index = instruction.value(Field::Index).unwrap_or_default();
                let value = self.special(index).ok_or_else(unsupported)?;
                self.write(instruction, &[value])?;
            }
            Code::Cs2r
                if !instruction.flag(Field::Wide)
                    && instruction.value(Field::Index) != Some(255) =>
            {
                let index = instruction.value(Field::Index).unwrap_or_default();
                let value = self.special(index).ok_or_else(unsupported)?;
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
            Code::Ldc | Code::Uldc if instruction.has(Field::Handle) => {
                let Some(isa::Source { value: isa::Value::Uniform(handle), .. }) =
                    instruction.source(Field::Handle)
                else {
                    return Err(unsupported());
                };
                let offset = instruction.value(Field::Offset).unwrap_or_default() as u16;
                let base_off = if instruction.has(Field::C) {
                    let index = self.plain(instruction, Field::C, 0)?;
                    let disp = self.number(i32::from(offset as i16) as u32);
                    self.emit(Op::Add, &[index, disp])
                } else {
                    self.number(offset.into())
                };
                let (bytes, words, signed) = match instruction.named(Field::Type) {
                    Some("U8") => (1_u8, 1_u32, false),
                    Some("S8") => (1, 1, true),
                    Some("U16") => (2, 1, false),
                    Some("S16") => (2, 1, true),
                    Some("B32") => (4, 1, false),
                    Some("B64") => (4, 2, false),
                    Some("B128") => (4, 4, false),
                    _ => return Err(unsupported()),
                };
                let mut values = Vec::with_capacity(words as usize);
                for word in 0..words {
                    let off =
                        if word == 0 { base_off } else { self.with(Op::Add, base_off, word * 4) };
                    values.push(self.load_bindless_cbuf(
                        instruction,
                        handle,
                        off,
                        bytes,
                        signed,
                    )?);
                }
                self.write(instruction, &values)?;
            }
            Code::Ldg | Code::Stg | Code::Lds | Code::Sts | Code::Ldl | Code::Stl => {
                refuse(
                    Self::writes(instruction, Field::PredicateOut)
                        || instruction.flag(Field::ZeroDetect),
                )?;
                let space = match instruction.op() {
                    Code::Ldg | Code::Stg => Space::Global,
                    Code::Lds | Code::Sts => Space::Shared,
                    _ => Space::Local,
                };
                if space == Space::Global
                    && matches!(
                        instruction.named(Field::Order),
                        Some("STRONG_CTA" | "STRONG_GPU" | "STRONG_SYS")
                    )
                {
                    self.program.coherent_global = true;
                }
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
                if matches!(instruction.op(), Code::Stg | Code::Sts | Code::Stl) {
                    for word in 0..words {
                        let [low, high] = self.word_of(address, word);
                        let value = self.plain(instruction, Field::Data, word as u8)?;
                        self.emit(Op::Store { space, bytes }, &[low, high, guard, value]);
                    }
                } else {
                    let also = self.predicate(instruction, Field::PredicateIn);
                    let when = self.emit(Op::Both, &[guard, also]);
                    let mut values = Vec::new();
                    for word in 0..words {
                        let [low, high] = self.word_of(address, word);
                        let load = Op::Load { space, bytes, signed };
                        values.push(self.emit(load, &[low, high, when]));
                    }
                    self.write(instruction, &values)?;
                }
            }
            Code::Atomg | Code::AtomgCas | Code::Red | Code::Atoms | Code::AtomsCas => {
                refuse(
                    Self::writes(instruction, Field::PredicateOut)
                        || instruction.named(Field::Operation) == Some("SPIN"),
                )?;
                let kind = instruction.named(Field::Type).unwrap_or_default();
                let whole = matches!(kind, "U32" | "S32");
                let compares = matches!(instruction.op(), Code::AtomgCas | Code::AtomsCas);
                let atomic = if compares && whole {
                    Atomic::CompareExchange
                } else {
                    Self::atomic(instruction).ok_or_else(unsupported)?
                };
                let shared = matches!(instruction.op(), Code::Atoms | Code::AtomsCas);
                let space = if shared { Space::Shared } else { Space::Global };
                if space == Space::Global
                    && matches!(
                        instruction.named(Field::Order),
                        Some("STRONG_CTA" | "STRONG_GPU" | "STRONG_SYS")
                    )
                {
                    self.program.coherent_global = true;
                }
                let [low, high] = self.address(instruction)?;
                let mut arguments = vec![low, high, self.guard];
                if compares {
                    arguments.push(self.plain(instruction, Field::C, 0)?);
                    arguments.push(self.plain(instruction, Field::B, 0)?);
                } else {
                    arguments.push(self.plain(instruction, Field::Data, 0)?);
                }
                let old = self.emit(Op::Atomic { space, atomic }, &arguments);
                if instruction.op() != Code::Red {
                    self.write(instruction, &[old])?;
                }
            }
            Code::Bar => {
                refuse(!instruction.guard().is_true() || !self.counts_lanes())?;
                self.emit(Op::Barrier, &[]);
            }
            Code::Membar => {
                let workgroup = instruction.named(Field::Order) == Some("CTA");
                self.emit(Op::Fence { workgroup }, &[]);
            }
            Code::Errbar => {
                self.emit(Op::Fence { workgroup: false }, &[]);
            }
            Code::Ldgdepbar => {
                self.emit(Op::Fence { workgroup: true }, &[]);
            }
            Code::Depbar => {
                // DEPBAR.LE SB0 waits on LDGSTS copy groups; emit a CTA fence when LDGSTS is used.
                if self.uses_ldgsts && instruction.value(Field::Index) == Some(0) {
                    self.emit(Op::Fence { workgroup: true }, &[]);
                }
            }
            Code::Ldgsts => {
                let words = match instruction.named(Field::Type) {
                    Some("B32") => 1_u32,
                    Some("B64") => 2,
                    Some("B128") => 4,
                    _ => return Err(unsupported()),
                };
                let shared_base = self.plain(instruction, Field::Shared, 0)?;
                let shared_off =
                    (instruction.value(Field::SharedOffset).unwrap_or_default() * 16) as u32;
                let shared_addr = self.with(Op::Add, shared_base, shared_off);
                let mut glob_lo = self.plain(instruction, Field::A, 0)?;
                let mut glob_hi = self.plain(instruction, Field::A, 1)?;
                let glob_off = instruction.value(Field::Offset).unwrap_or_default();
                if glob_off != 0 {
                    let off_lo = self.number(glob_off as u32);
                    let off_hi = self.number((glob_off >> 32) as u32);
                    let next_lo = self.emit(Op::Add, &[glob_lo, off_lo]);
                    let carry = self.emit(Op::Less { signed: false }, &[next_lo, off_lo]);
                    let carry = self.one_if(carry);
                    glob_lo = next_lo;
                    glob_hi = self.emit(Op::Add, &[glob_hi, off_hi]);
                    glob_hi = self.emit(Op::Add, &[glob_hi, carry]);
                }
                let enable = self.predicate(instruction, Field::PredicateIn);
                let load_when = self.emit(Op::Both, &[self.guard, enable]);
                let zero = self.number(0);
                let guard = self.guard;
                for word in 0..words {
                    let [lo, hi] = self.word_of([glob_lo, glob_hi], word);
                    let val = self.emit(
                        Op::Load { space: Space::Global, bytes: 4, signed: false },
                        &[lo, hi, load_when],
                    );
                    let dst = self.with(Op::Add, shared_addr, word * 4);
                    self.emit(
                        Op::Store { space: Space::Shared, bytes: 4 },
                        &[dst, zero, guard, val],
                    );
                }
                self.uses_ldgsts = true;
            }
            Code::Movm => {
                refuse(!self.counts_lanes() || instruction.named(Field::Mode) != Some("MT88"))?;
                let src = self.plain(instruction, Field::A, 0)?;
                let lane = self.emit(Op::Input(Input::Lane), &[]);
                let yes = self.truth(true);
                let low2 = self.with(Op::And, lane, 3);
                let row8 = self.with(Op::ShiftLeft, low2, 3);
                let grp = self.with(Op::ShiftRight { signed: false }, lane, 3);
                let lane0 = self.emit(Op::Add, &[row8, grp]);
                let lane1 = self.with(Op::Add, lane0, 4);
                let w0 = self.emit(Op::Shuffle, &[src, lane0, yes]);
                let w1 = self.emit(Op::Shuffle, &[src, lane1, yes]);
                let row = self.with(Op::ShiftRight { signed: false }, lane, 2);
                let odd = self.with(Op::And, row, 1);
                let shift = self.with(Op::ShiftLeft, odd, 4);
                let lo = self.emit(Op::ShiftRight { signed: false }, &[w0, shift]);
                let lo = self.with(Op::And, lo, 0xffff);
                let hi = self.emit(Op::ShiftRight { signed: false }, &[w1, shift]);
                let hi = self.with(Op::ShiftLeft, hi, 16);
                let result = self.emit(Op::Or, &[lo, hi]);
                self.write(instruction, &[result])?;
            }
            Code::Ldsm => {
                refuse(!self.counts_lanes() || !instruction.guard().is_true())?;
                let count: u32 = match instruction.named(Field::Count) {
                    Some("1") => 1,
                    Some("2") => 2,
                    Some("4") => 4,
                    _ => return Err(unsupported()),
                };
                let transpose = match instruction.named(Field::Size) {
                    Some("M88") => false,
                    Some("MT88") => true,
                    _ => return Err(unsupported()),
                };
                let mut address = self.plain(instruction, Field::A, 0)?;
                if instruction.has(Field::Base) {
                    let base = self.plain(instruction, Field::Base, 0)?;
                    address = self.emit(Op::Add, &[address, base]);
                }
                let imm_off = instruction.value(Field::Offset).unwrap_or_default() as u32;
                let lane = self.emit(Op::Input(Input::Lane), &[]);
                let yes = self.truth(true);
                let zero = self.number(0);
                let guard = self.guard;
                let mut results = Vec::with_capacity(count as usize);
                if transpose {
                    // MT88: lane t receives stored rows 2*(t%4) and 2*(t%4)+1 at column t/4 (16 bits each).
                    let low2 = self.with(Op::And, lane, 3);
                    let row_base = self.with(Op::ShiftLeft, low2, 1);
                    let col = self.with(Op::ShiftRight { signed: false }, lane, 2);
                    let col_bytes = self.with(Op::ShiftLeft, col, 1);
                    for matrix in 0..count {
                        let mut halves = [zero; 2];
                        for half in 0..2_u32 {
                            let src_lane = self.with(Op::Add, row_base, matrix * 8 + half);
                            let row_addr = self.emit(Op::Shuffle, &[address, src_lane, yes]);
                            let addr = self.emit(Op::Add, &[row_addr, col_bytes]);
                            let addr = self.with(Op::Add, addr, imm_off);
                            halves[half as usize] = self.emit(
                                Op::Load { space: Space::Shared, bytes: 2, signed: false },
                                &[addr, zero, guard],
                            );
                        }
                        let hi = self.with(Op::ShiftLeft, halves[1], 16);
                        results.push(self.emit(Op::Or, &[halves[0], hi]));
                    }
                } else {
                    // M88: lane t receives 32 bits at row t/4, byte (t%4)*4 of matrix m.
                    let row = self.with(Op::ShiftRight { signed: false }, lane, 2);
                    let low2 = self.with(Op::And, lane, 3);
                    let col_bytes = self.with(Op::ShiftLeft, low2, 2);
                    for matrix in 0..count {
                        let src_lane =
                            if matrix == 0 { row } else { self.with(Op::Add, row, matrix * 8) };
                        let row_addr = self.emit(Op::Shuffle, &[address, src_lane, yes]);
                        let addr = self.emit(Op::Add, &[row_addr, col_bytes]);
                        let addr = self.with(Op::Add, addr, imm_off);
                        let word = self.emit(
                            Op::Load { space: Space::Shared, bytes: 4, signed: false },
                            &[addr, zero, guard],
                        );
                        results.push(word);
                    }
                }
                self.write(instruction, &results)?;
            }
            Code::Hmma => {
                refuse(
                    !self.counts_lanes()
                        || !instruction.guard().is_true()
                        || instruction.named(Field::SourceFormat) != Some("F16"),
                )?;
                let depth: u8 = match instruction.named(Field::Size) {
                    Some("M16N8K8") => 8,
                    Some("M16N8K16") => 16,
                    _ => return Err(unsupported()),
                };
                let f32_acc = match instruction.named(Field::Format) {
                    Some("TO_F16") => false,
                    Some("TO_F32") => true,
                    _ => return Err(unsupported()),
                };
                let zero = self.number(0);
                let a0 = self.plain(instruction, Field::A, 0)?;
                let a1 = self.plain(instruction, Field::A, 1)?;
                let (a2, a3) = if depth == 16 {
                    (self.plain(instruction, Field::A, 2)?, self.plain(instruction, Field::A, 3)?)
                } else {
                    (zero, zero)
                };
                let b0 = self.plain(instruction, Field::B, 0)?;
                let b1 = if depth == 16 { self.plain(instruction, Field::B, 1)? } else { zero };
                let c_words = if f32_acc { 4_u8 } else { 2 };
                let mut args = vec![a0, a1, a2, a3, b0, b1];
                for w in 0..c_words {
                    args.push(self.plain(instruction, Field::C, w)?);
                }
                let results: Vec<Value> = (0..c_words)
                    .map(|word| self.emit(Op::Hmma { depth, f32_acc, word }, &args))
                    .collect();
                self.write(instruction, &results)?;
            }
            // Which cache a line is in changes nothing: a fence is what makes others see it.
            Code::Cctl | Code::Nanosleep => {}
            Code::BmovTo => {}
            Code::BmovFrom => {
                let value = self.emit(Op::Input(Input::Convergence), &[]);
                self.write(instruction, &[value])?;
            }

            Code::Vote | Code::Voteu => {
                refuse(!self.counts_lanes())?;
                let say = self.predicate(instruction, Field::PredicateIn);
                let guard = self.guard;
                let vote = match instruction.named(Field::Operation) {
                    Some("ALL") => Vote::All,
                    Some("ANY") => Vote::Any,
                    _ => Vote::Same,
                };
                let result = self.emit(Op::Vote(vote), &[say, guard]);
                let bits = self.emit(Op::Ballot, &[say, guard]);
                self.write_predicate(instruction, Field::PredicateOut, result);
                self.write(instruction, &[bits])?;
            }
            Code::Match => {
                // The predicate, and the lanes that agree or none.
                refuse(!self.counts_lanes() || instruction.named(Field::Operation) != Some("ALL"))?;
                let guard = self.guard;
                let word = self.plain(instruction, Field::A, 0)?;
                let mut same = self.emit(Op::SameWord, &[word, guard]);
                if instruction.named(Field::Type) == Some("B64") {
                    let word = self.plain(instruction, Field::A, 1)?;
                    let also = self.emit(Op::SameWord, &[word, guard]);
                    same = self.emit(Op::Both, &[same, also]);
                }
                let bits = self.emit(Op::Ballot, &[same, guard]);
                self.write_predicate(instruction, Field::PredicateOut, same);
                self.write(instruction, &[bits])?;
            }
            Code::Redux => {
                refuse(!self.counts_lanes())?;
                let signed = instruction.named(Field::Signed) == Some("S32");
                let reduction = match instruction.named(Field::Operation) {
                    Some("SUM") => Reduction::Sum,
                    Some("MIN") => Reduction::Min { signed },
                    Some("MAX") => Reduction::Max { signed },
                    Some("AND") => Reduction::And,
                    Some("OR") => Reduction::Or,
                    Some("XOR") => Reduction::Xor,
                    _ => return Err(unsupported()),
                };
                let word = self.plain(instruction, Field::A, 0)?;
                let value = self.emit(Op::Reduce(reduction), &[word, self.guard]);
                self.write(instruction, &[value])?;
            }
            Code::Shfl => self.shuffle(instruction)?,
            Code::Fswzadd => self.swizzled(instruction)?,
            Code::Ald | Code::Ast | Code::Ipa => self.attribute(instruction)?,
            Code::Isberd | Code::Isbewr => self.stage_buffer(instruction)?,
            Code::Tex | Code::Tld | Code::Tld4 => self.texture(instruction, environment)?,
            Code::Txd => self.texture_gradient(instruction, environment)?,
            Code::Txq => self.texture_size(instruction, environment)?,
            Code::Tmml => self.texture_level(instruction, environment)?,
            Code::Pixld => {
                refuse(
                    self.stage != Stage::Fragment
                        || instruction.named(Field::Operation) != Some("MY_INDEX")
                        || Self::writes(instruction, Field::PredicateOut),
                )?;
                let sample_id = self.emit(Op::Input(Input::SampleId), &[]);
                self.write(instruction, &[sample_id])?;
            }
            Code::SuldFormatted
            | Code::SustFormatted
            | Code::Suatom
            | Code::SuatomCas
            | Code::Sured => {
                self.image(instruction, environment)?;
            }
            Code::Kill if self.stage == Stage::Fragment => {
                let also = self.predicate(instruction, Field::PredicateIn);
                let when = self.emit(Op::Both, &[self.guard, also]);
                self.emit(Op::Discard, &[when]);
            }
            _ => return Err(unsupported()),
        }
        Ok(())
    }
}

mod drawing;
mod numbers;
#[cfg(test)]
mod tests;
mod textures;
