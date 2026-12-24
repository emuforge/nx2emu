//! Writes x86-64 instructions.

/// A host register by its number.
pub type Reg = u8;
pub const RAX: Reg = 0;
pub const RCX: Reg = 1;
pub const RDX: Reg = 2;

/// Memory at a register, with another one times a power of two, and a number added.
#[derive(Clone, Copy)]
pub struct Address {
    pub base: Reg,
    pub index: Option<(Reg, u8)>,
    pub offset: i32,
}

/// Machine code that is being written.
#[derive(Default)]
pub struct Assembler {
    pub code: Vec<u8>,
}

impl Assembler {
    pub fn byte(&mut self, byte: u8) {
        self.code.push(byte);
    }

    #[expect(clippy::too_many_arguments)]
    /// The prefixes and the opcode. `opcode` has 0x0f in its second byte when it is one of those.
    pub fn opcode(
        &mut self,
        prefix: u8,
        wide: bool,
        opcode: u32,
        reg: Reg,
        index: Reg,
        base: Reg,
        byte: bool,
    ) {
        if prefix != 0 {
            self.byte(prefix);
        }
        let rex = 0x40 | u8::from(wide) << 3 | (reg >> 3) << 2 | (index >> 3) << 1 | base >> 3;
        if rex != 0x40 || byte {
            self.byte(rex);
        }
        if opcode > 0xff {
            self.byte((opcode >> 8) as u8);
        }
        self.byte(opcode as u8);
    }

    /// An instruction with two registers.
    pub fn rr(&mut self, wide: bool, opcode: u32, reg: Reg, rm: Reg) {
        self.opcode(0, wide, opcode, reg, 0, rm, false);
        self.byte(0xc0 | (reg & 7) << 3 | rm & 7);
    }

    pub fn at(&mut self, reg: Reg, address: Address) {
        let Address { base, index, offset } = address;
        let mode = match offset {
            0 if base & 7 != 5 => 0,
            -128..=127 => 0x40,
            _ => 0x80,
        };
        if index.is_some() || base & 7 == 4 {
            self.byte(mode | (reg & 7) << 3 | 4);
            let (index, scale) = index.unwrap_or((4, 0));
            self.byte(scale << 6 | (index & 7) << 3 | base & 7);
        } else {
            self.byte(mode | (reg & 7) << 3 | base & 7);
        }
        match mode {
            0 => {}
            0x40 => self.byte(offset as u8),
            _ => self.code.extend(offset.to_le_bytes()),
        }
    }

    /// An instruction with a register and memory.
    pub fn rm(
        &mut self,
        prefix: u8,
        wide: bool,
        opcode: u32,
        reg: Reg,
        address: Address,
        byte: bool,
    ) {
        let index = address.index.map_or(0, |(index, _)| index);
        self.opcode(prefix, wide, opcode, reg, index, address.base, byte);
        self.at(reg, address);
    }

    /// An instruction with a register and a number: 0 is ADD, 1 OR, 4 AND, 5 SUB, 6 XOR and 7 CMP.
    pub fn ri(&mut self, wide: bool, kind: u8, rm: Reg, value: i32) {
        let short = i8::try_from(value).is_ok();
        self.opcode(0, wide, if short { 0x83 } else { 0x81 }, 0, 0, rm, false);
        self.byte(0xc0 | kind << 3 | rm & 7);
        if short {
            self.byte(value as u8);
        } else {
            self.code.extend(value.to_le_bytes());
        }
    }

    /// 0 is ROL, 1 ROR, 4 SHL, 5 SHR and 7 SAR.
    pub fn shift(&mut self, wide: bool, kind: u8, rm: Reg, by: u32) {
        if by != 0 {
            self.opcode(0, wide, 0xc1, 0, 0, rm, false);
            self.byte(0xc0 | kind << 3 | rm & 7);
            self.byte(by as u8);
        }
    }

    /// BMI2's shifts by a register: they leave the flags alone. `prefix` is 1 for SHLX, 3 for SHRX and 2 for SARX.
    pub fn shift_by(&mut self, wide: bool, prefix: u8, to: Reg, from: Reg, by: Reg) {
        self.vex(wide, prefix, 2, to, from, by);
        self.byte(0xf7);
        self.byte(0xc0 | (to & 7) << 3 | from & 7);
    }

    pub fn vex(&mut self, wide: bool, prefix: u8, map: u8, reg: Reg, rm: Reg, other: Reg) {
        self.byte(0xc4);
        self.byte((!reg >> 3 & 1) << 7 | 1 << 6 | (!rm >> 3 & 1) << 5 | map);
        self.byte(u8::from(wide) << 7 | (!other & 15) << 3 | prefix);
    }

    /// RORX: it leaves the flags alone.
    pub fn rotate(&mut self, wide: bool, to: Reg, from: Reg, by: u32) {
        self.vex(wide, 3, 3, to, from, 0);
        self.byte(0xf0);
        self.byte(0xc0 | (to & 7) << 3 | from & 7);
        self.byte(by as u8);
    }

    pub fn mov(&mut self, wide: bool, to: Reg, from: Reg) {
        // A move of 32 bits clears the others.
        if to != from || !wide {
            self.rr(wide, 0x8b, to, from);
        }
    }

    pub fn number(&mut self, to: Reg, value: u64) {
        if let Ok(low) = u32::try_from(value) {
            self.opcode(0, false, 0xb8 | u32::from(to & 7), 0, 0, to, false);
            self.code.extend(low.to_le_bytes());
        } else if let Ok(low) = i32::try_from(value.cast_signed()) {
            self.opcode(0, true, 0xc7, 0, 0, to, false);
            self.byte(0xc0 | to & 7);
            self.code.extend(low.to_le_bytes());
        } else {
            self.opcode(0, true, 0xb8 | u32::from(to & 7), 0, 0, to, false);
            self.code.extend(value.to_le_bytes());
        }
    }

    pub fn lea(&mut self, wide: bool, to: Reg, address: Address) {
        self.rm(0, wide, 0x8d, to, address, false);
    }
}
