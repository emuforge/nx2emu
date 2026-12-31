//! Register shadowing for native Ampere instructions that address high guest registers.

use super::instruction::Instruction;

/// Rewritten instruction and bank-copy prologue/epilogue for shadowing high guest registers.
#[derive(Debug, Clone)]
pub struct RegisterPressure {
    /// Rewritten instruction with high register quartets remapped into borrowed low quartets.
    pub instruction: Instruction,
    /// Maxwell bank-copy instructions emitted before the lowered instruction.
    pub prefix: Vec<u64>,
    /// Maxwell bank-copy instructions emitted after the lowered instruction.
    pub suffix: Vec<u64>,
    /// Whether the instruction's register operands could be validly shadowed.
    pub valid: bool,
}

impl RegisterPressure {
    /// Creates a valid `RegisterPressure` wrapping `instruction` with empty prefix and suffix.
    #[inline]
    pub fn new(instruction: Instruction) -> Self {
        Self { instruction, prefix: Vec::new(), suffix: Vec::new(), valid: true }
    }
}

/// Encodes a Maxwell internal bank-transfer MOV between shadow banks and the architectural bank.
#[inline]
pub fn native_register_copy(
    destination_bank: u32,
    destination: u32,
    source_bank: u32,
    source: u32,
) -> u64 {
    0x5c98_0000_0007_0000u64
        | (10u64 << 44)
        | u64::from(destination)
        | (u64::from(destination_bank) << 8)
        | (u64::from(source_bank) << 10)
        | (u64::from(source) << 20)
}

/// Preserves high guest registers in SSA while borrowing aligned low quartets for one native
/// instruction. The expanded instruction owns its temporary bank.
pub fn prepare_register_pressure(input: &Instruction, reserved: u32) -> RegisterPressure {
    let mut result = RegisterPressure::new(*input);
    if !(4..=246).contains(&reserved) || (reserved & 3) != 0 {
        result.valid = false;
        return result;
    }
    let mut operands: Vec<(u32, u32)> = Vec::new();
    let mut push = |bit: u32, count: u32| operands.push((bit, count));
    let opcode = input.bits(0, 12);
    match opcode {
        0xa02 | 0xc3e | 0x802 | 0xb08 | 0xd08 | 0x908 | 0x919 | 0xa13 | 0xc13 | 0xd00 | 0xd06
        | 0xd09 | 0xa45 | 0xc45 => {
            push(16, 1);
        }
        0xa0c | 0x804 | 0x80b | 0x80c | 0x434 | 0x634 | 0xa0b | 0xc0b | 0xc0c => {
            push(24, 1);
        }
        0x20c | 0x20b | 0x234 => {
            push(24, 1);
            push(32, 1);
        }
        0x807 | 0xa07 | 0xc07 | 0x808 | 0x920 | 0xa08 | 0xc08 | 0x923 | 0x820 | 0xa20 | 0x421
        | 0x832 | 0xa32 | 0x430 | 0x630 | 0x840 | 0x821 | 0xa21 | 0xe21 | 0x809 | 0xa09 | 0xc09
        | 0x80a | 0xa0a | 0xc0a => {
            push(16, 1);
            push(24, 1);
        }
        0x207 | 0x208 | 0x220 | 0x221 | 0x209 | 0x232 | 0x240 | 0x20a | 0x217 => {
            push(16, 1);
            push(24, 1);
            push(32, 1);
        }
        0x805 => {
            push(16, 2);
        }
        0xc17 | 0x817 | 0xa17 => {
            push(16, 1);
            push(24, 1);
        }
        0xa24 | 0xc24 | 0xa23 | 0x623 | 0x423 => {
            // Includes IMAD with a uniform multiplier: Rd, Ra and the addend Rc are registers.
            push(16, 1);
            push(24, 1);
            push(64, 1);
        }
        0x621 => {
            push(16, 1);
            push(24, 1);
        }
        0x321 => {
            push(16, input.bits(74, 2) + 1);
            push(24, 1);
            push(32, 1);
        }
        0x322 => {
            push(24, 1);
            push(32, input.bits(74, 2) + 1);
        }
        0x927 => {
            push(24, 1);
            push(32, 1);
        }
        0x9a8 => {
            // ATOMG: result in Rd, data operand at bit 32.
            push(16, 1);
            push(32, 1);
        }
        0x38d => {
            // ATOMS.CAS: result in Rd, address in Ra, compare in Rb, new value in Rc.
            push(16, 1);
            push(24, 1);
            push(32, 1);
            push(64, 1);
        }
        0xf60 => {
            // TEX with a uniform handle. Shadow the complete packed register tuples.
            const COORDINATES: [u32; 8] = [1, 2, 3, 3, 2, 3, 0, 4];
            let coords = COORDINATES[input.bits(61, 3) as usize];
            let lod = input.bits(87, 3);
            let has_lod = u32::from(lod == 2 || lod == 3 || lod == 6 || lod == 7);
            let count = coords + has_lod + input.bits(76, 1) + input.bits(78, 1);
            let in_a = if count <= 4 { count.div_ceil(2) } else { coords };
            let channels = input.bits(72, 4).count_ones();
            let half = input.bits(79, 1) != 0;
            let width = if half { 1 } else { 2 };
            let results = if half { channels.div_ceil(2) } else { channels };
            let split = input.bits(64, 8) != 255;
            if channels == 0 || coords == 0 {
                result.valid = false;
                return result;
            }
            push(16, if split { results.min(width) } else { results });
            push(24, in_a);
            if count > in_a {
                push(32, count - in_a);
            }
            if split && results > width {
                push(64, results - width);
            }
        }
        0x36d | 0xb6c | 0xf6c => {
            // TXD.B prefixes the coordinates with a GPR handle.
            // TXD: results in Rd/Rd+1 and the second pair, coordinates in Ra (Ra+2 is the layer
            // of ARRAY_2D), gradients in Rb..Rb+3.
            push(16, 2);
            push(24, (if input.bits(61, 3) == 5 { 3 } else { 2 }) + u32::from(opcode == 0x36d));
            push(32, 4);
            push(64, 2);
        }
        0x224 | 0x223 => {
            push(16, 1);
            push(24, 1);
            push(32, 1);
            push(64, 1);
        }
        0x81a => {
            push(16, 1);
            push(24, 1);
        }
        0x308 | 0x202 | 0x243 | 0x245 | 0x305 | 0x306 | 0x307 | 0x213 | 0x300 | 0x301 | 0x304
        | 0x309 => {
            push(16, 1);
            push(32, 1);
        }
        0x23e => {
            push(16, 1);
            push(if input.bits(78, 1) != 0 { 64 } else { 24 }, 1);
            push(32, 1);
        }
        0xa3e => {
            push(16, 1);
            push(if input.bits(78, 1) != 0 { 64 } else { 24 }, 1);
        }
        0xb05 | 0xd05 => {
            push(16, 1);
        }
        0x59f => {
            let dim = input.bits(61, 3);
            push(
                24,
                if dim == 1 {
                    1
                } else if dim >= 4 {
                    3
                } else {
                    2
                },
            );
            push(32, 1);
        }
        0x98e => {
            push(24, if input.bits(72, 1) != 0 { 2 } else { 1 });
            let kind = input.bits(73, 3);
            push(32, if kind == 2 || kind == 5 { 2 } else { 1 });
        }
        0x310 => {
            push(16, if input.bits(75, 2) == 3 { 2 } else { 1 });
            push(32, if input.bits(84, 2) == 3 { 2 } else { 1 });
        }
        0xa28 | 0x629 => {
            push(16, 2);
            push(24, 2);
        }
        0x228 => {
            push(16, 2);
            push(24, 2);
            push(32, 2);
        }
        0x22b => {
            push(16, 2);
            push(24, 2);
            push(32, 2);
            push(64, 2);
        }
        0xa2b | 0x62b | 0x229 => {
            push(16, 2);
            push(24, 2);
            push(64, 2);
        }
        0x21a => {
            push(16, 1);
            push(24, 1);
            push(32, 1);
        }
        0x433 | 0x633 => {
            push(16, 1);
            push(24, 1);
        }
        0x233 => {
            push(16, 1);
            push(24, 1);
            push(32, 1);
        }
        0x810 | 0xa10 | 0xc10 | 0x812 | 0xa12 | 0xc12 | 0x824 | 0x823 | 0x831 | 0x424 | 0x624
        | 0x431 | 0x631 | 0xa31 | 0xc23 | 0xe23 | 0x822 | 0x816 => {
            // Includes LOP3.LUT with constant buffer and uniform B (no register in B's field).
            push(16, 1);
            push(24, 1);
            push(64, 1);
        }
        0x230 | 0x231 | 0x226 => {
            push(16, 1);
            push(24, 1);
            push(32, 1);
            push(64, 1);
        }
        0x419 | 0x819 | 0xc19 => {
            // Includes SHF with a uniform shift amount: Rd and low/high words are registers.
            push(16, 1);
            push(24, 1);
            push(64, 1);
        }
        0x210 | 0x211 | 0x212 | 0x219 => {
            // Includes SHF register form: Rd, low word, shift amount, high word.
            push(16, 1);
            push(24, 1);
            push(32, 1);
            push(64, 1);
        }
        0xa11 | 0x811 | 0xc11 => {
            push(16, 1);
            push(24, 1);
            push(64, 1);
        }
        0x225 | 0x227 | 0x625 | 0x825 => {
            push(16, if opcode == 0x227 { 1 } else { 2 });
            push(24, 1);
            if opcode == 0x225 || opcode == 0x227 {
                push(32, 1);
                push(64, 2);
            }
            if opcode == 0x625 {
                push(64, 1);
            }
            if opcode == 0x825 {
                push(64, 2);
            }
        }
        0x83b => {
            push(16, 1u32 << input.bits(72, 2));
            push(24, 1);
        }
        0x23c => {
            let k16 = input.bits(75, 1) != 0;
            push(16, 2);
            push(24, if k16 { 4 } else { 2 });
            push(32, if k16 { 2 } else { 1 });
            push(64, 2);
        }
        0x388 | 0x984 | 0x988 => {
            let width = input.bits(73, 3);
            let count = if width == 6 {
                4
            } else if width == 5 {
                2
            } else {
                1
            };
            push(if opcode == 0x984 { 16 } else { 32 }, count);
            push(24, 1);
        }
        0x387 | 0x983 | 0x987 => {
            let width = input.bits(73, 3);
            let count = if width == 6 {
                4
            } else if width == 5 {
                2
            } else {
                1
            };
            push(if opcode == 0x983 { 16 } else { 32 }, count);
            push(24, 1);
        }
        0x381 | 0x386 | 0x980 | 0x981 | 0x986 => {
            let width = input.bits(73, 3);
            let count = if width == 6 {
                4
            } else if width == 5 {
                2
            } else {
                1
            };
            push(if opcode == 0x386 || opcode == 0x986 { 32 } else { 16 }, count);
            push(
                24,
                if opcode == 0x381
                    || opcode == 0x386
                    || input.bits(90, 1) != 0
                    || (opcode == 0x980 && input.bits(91, 1) == 0)
                {
                    2
                } else {
                    1
                },
            );
        }
        _ => {
            result.valid = false;
            return result;
        }
    }

    let mut used = [false; 256];
    let mut groups = [false; 64];
    for &(bit, count) in &operands {
        let reg = input.bits(bit, 8);
        if reg == 255 {
            continue;
        }
        if reg + count > 255
            || (reg < reserved && reg + count > reserved)
            || (reg >= reserved && reg / 4 != (reg + count - 1) / 4)
        {
            result.valid = false;
            return result;
        }
        for component in 0..count {
            let idx = (reg + component) as usize;
            used[idx] = true;
            if reg + component >= reserved {
                groups[idx / 4] = true;
            }
        }
    }

    let mut mapped = [0u32; 64];
    for (group, &needs_map) in groups.iter().enumerate() {
        if !needs_map {
            continue;
        }
        let mut borrow = reserved;
        while borrow >= 4 {
            borrow -= 4;
            let b = borrow as usize;
            if !used[b] && !used[b + 1] && !used[b + 2] && !used[b + 3] {
                break;
            }
        }
        let b = borrow as usize;
        if used[b] || used[b + 1] || used[b + 2] || used[b + 3] {
            result.valid = false;
            return result;
        }
        mapped[group] = borrow;
        for component in 0..4u32 {
            let low = borrow + component;
            let high = (group as u32) * 4 + component;
            used[low as usize] = true;
            result.prefix.push(native_register_copy(2, low, 0, low));
            result.prefix.push(native_register_copy(0, low, 1, high));
            result.suffix.push(native_register_copy(1, high, 0, low));
            result.suffix.push(native_register_copy(0, low, 2, low));
        }
    }

    for &(bit, _count) in &operands {
        let reg = input.bits(bit, 8);
        if reg == 255 || !groups[(reg / 4) as usize] {
            continue;
        }
        let replacement = mapped[(reg / 4) as usize] + reg % 4;
        let word = (bit / 32) as usize;
        let shift = bit % 32;
        result.instruction.words[word] =
            (result.instruction.words[word] & !(255u32 << shift)) | (replacement << shift);
    }
    result
}
