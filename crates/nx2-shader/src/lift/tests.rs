use super::lift;
use crate::eval::{Memory, Place, run};
use crate::isa::assemble;
use crate::{
    ComputeSizes, Environment, Error, HostProfile, Resource, Stage, TexelKind, TextureKind,
    translate,
};
use std::collections::BTreeMap;

/// A program, 32 words of bank 0, and memory by address. The words at 0x10 and 0x18 are pointers.
struct World {
    code: Vec<u128>,
    memory: BTreeMap<u64, u32>,
}

impl World {
    fn new(text: &str) -> Self {
        let code = text.lines().map(str::trim).filter(|line| !line.is_empty());
        let code = code.map(|line| assemble(line).unwrap_or_else(|e| panic!("{e}")).bits());
        Self { code: code.collect(), memory: BTreeMap::new() }
    }

    /// Runs one invocation, and gives what is at 0x1_0000_0000.
    fn run(mut self) -> u32 {
        let program = lift(&mut self).unwrap();
        run(&program, &[Place::default()], &mut self, 1000).unwrap();
        self.memory[&0x1_0000_0000]
    }
}

impl Environment for World {
    fn header(&self) -> &[u32; 32] {
        &[0; 32]
    }
    fn instruction(&mut self, offset: u32) -> Option<u128> {
        self.code.get(offset as usize / 16).copied()
    }
    fn constant(&mut self, _: u32, offset: u32) -> Option<u32> {
        Some(match offset {
            0x14 | 0x1c => 1,
            0x18 => 0x1000,
            _ => 0,
        })
    }
    fn texture(&mut self, _: u32) -> Option<(TextureKind, TexelKind)> {
        None
    }
    fn is_pointer(&mut self, _: u32, offset: u32) -> bool {
        matches!(offset, 0x10 | 0x18)
    }
    fn compute(&self) -> ComputeSizes {
        ComputeSizes { workgroup: [1; 3], ..ComputeSizes::default() }
    }
    fn mesh(&self) -> [u32; 3] {
        [0; 3]
    }
}

impl Memory for World {
    fn constant(&mut self, bank: u8, offset: u32) -> u32 {
        Environment::constant(self, bank.into(), offset).unwrap()
    }
    fn load(&mut self, address: u64, _: u8) -> Option<u32> {
        self.memory.get(&address).copied()
    }
    fn store(&mut self, address: u64, _: u8, value: u32) -> bool {
        self.memory.insert(address, value);
        true
    }
}

const POINTER: &str = "ULDC.B64 UR4, c[0x0][0x10]\n";
const DONE: &str = "\nSTG.UR64.B32 RZ, UR4, 0x0, R0\nEXIT PT";

fn result(text: &str) -> u32 {
    World::new(&format!("{POINTER}{text}{DONE}")).run()
}

/// Results worked out by hand.
#[test]
fn instructions_have_these_results() {
    let mov = |register: u32, value: u32| format!("MOV R{register}, {value:#x}, lanes=0xf\n");
    // 0x1_ffff_ffff + 1 in two words.
    let pair = mov(2, !0) + &mov(3, 1);
    let carry = "IADD3 R4, P0, PT, R2, 0x1, RZ, !PT, !PT\nIADD3.X R0, PT, PT, R3, RZ, RZ, P0, !PT";
    assert_eq!(result(&(pair + carry)), 2);
    // 5 - 5 has a carry, as 5 + !5 + 1 is 2^32.
    let minus = mov(2, 5) + "IADD3 R4, P0, PT, R2, -R2, RZ, !PT, !PT\nSEL R0, RZ, 0x7, !P0";
    assert_eq!(result(&minus), 7);
    let bytes = mov(2, 0x8877_6655) + &mov(3, 0x4433_2211) + "PRMT R0, R2, 0xb074, R3";
    assert_eq!(result(&bytes), 0xff55_4411);
    let shift = mov(2, 0x8000_0001) + &mov(3, 0xf000_0003);
    assert_eq!(result(&(shift.clone() + "SHF.R.U64 R0, R2, 0x4, R3")), 0x3800_0000);
    assert_eq!(result(&(shift.clone() + "SHF.R.S32.HI R0, RZ, 0x4, R3")), 0xff00_0000);
    assert_eq!(result(&(shift + "SHF.L.U64.HI R0, R2, 0x4, R3")), 0x38);
    assert_eq!(result(&(mov(2, 0xc) + "LOP3 R0, PT, R2, 0xa, RZ, 0x3c, !PT")), 6);
    assert_eq!(result(&(mov(2, 0x4b00_0000) + "F2I.S.TO_32.FROM_F32.RZ R0, -R2")), 0xff80_0000);
}

/// An instruction that writes its own guard still runs as a whole.
#[test]
fn a_guard_is_read_once() {
    let text = "MOV R2, 0xffffffff, lanes=0xf
        MOV R0, 0x3, lanes=0xf
        PLOP3 P0, PT, PT, PT, PT, 0xff, 0xff
        @P0 IADD3 R0, P0, PT, RZ, 0x4, RZ, !PT, !PT";
    assert_eq!(result(text), 4);
}

#[test]
fn an_address_needs_one_pointer() {
    let host = HostProfile::default();
    let translated = |text: &str| translate(Stage::Compute, &mut World::new(text), &host);
    let one = translated(&format!("{POINTER}{DONE}")).unwrap();
    let constants = Resource::ConstantBuffer { bank: 0, size: 0x18 };
    let buffer = Resource::StorageBuffer { bank: 0, offset: 0x10, written: true };
    assert!(one.resources.contains(&constants) && one.resources.contains(&buffer));
    assert_eq!((one.resources.len(), one.unstructured_blocks), (2, 0));

    let two = "ULDC.B64 UR4, c[0x0][0x10]\nULDC.B64 UR6, c[0x0][0x18]\nISETP.U32.AND.EQ P0, PT, R0, c[0x0][0x20], PT, PT
        MOV R2, UR4, lanes=0xf\nMOV R3, UR5, lanes=0xf\n@P0 MOV R2, UR6, lanes=0xf\n@P0 MOV R3, UR7, lanes=0xf
        STG.A64.UR64.B32 R2, URZ, 0x0, R0\nEXIT PT";
    let error = translated(two).unwrap_err().to_string();
    assert!(error.contains("2 pointers"), "{error}");
}

#[test]
fn what_is_not_translated_is_named() {
    let refused = |text: &str| lift(&mut World::new(text)).unwrap_err();
    for text in [
        "FADD.RM R0, R0, R0",
        "VOTE.ALL R0, PT, PT",
        "CALL.REL 0x0, PT",
        "TXQ.DIMENSION R0, RZ, R2",
    ] {
        let Error::Instruction { offset, name, unknown, .. } =
            refused(&format!("NOP\n{text}\nEXIT PT"))
        else {
            panic!("{text}");
        };
        assert_eq!((offset, unknown), (16, 0), "{text}");
        assert!(name.is_some_and(|name| text.starts_with(name)), "{text}: {name:?}");
    }
    let Error::Instruction { unknown, .. } = refused("CSMTEST P0, PT, PT, test=0x5\nEXIT PT")
    else {
        panic!("it is an instruction");
    };
    assert_eq!(unknown, 5 << 32);
    assert!(matches!(refused("NOP"), Error::Other(_)));
}
