//! Single instructions with the results that the pseudocode of the Arm manual gives. The words were made with LLVM's
//! assembler from the text next to them, and the results were worked out by hand.

use crate::decode;
use nx2_mem::{Fault, FaultKind, Permission, PhysicalMemory};
use nx2_types::{Clock, PAddr};

use super::*;

const CODE: u64 = 0x1000;
/// Two pages that can be written, one that can be read, and then nothing.
const DATA: u64 = 0x10000;

struct Still;
impl Clock for Still {
    fn ticks(&self) -> u64 {
        0x1234_5678_9abc
    }
    fn unix_seconds(&self) -> i64 {
        0
    }
}

pub fn space() -> AddressSpace {
    let space = AddressSpace::new(PhysicalMemory::new(0x8000), 39);
    space.map(VAddr(CODE), PAddr(0), 0x1000, Permission::RX).unwrap();
    space.map(VAddr(DATA), PAddr(0x1000), 0x2000, Permission::RW).unwrap();
    space.map(VAddr(DATA + 0x2000), PAddr(0x3000), 0x1000, Permission::R).unwrap();
    space
}

/// Runs one instruction of a program at `CODE`.
pub fn run_in(space: &AddressSpace, t: &mut ThreadContext, (word, _): (u32, &str)) -> Exit {
    space.memory().write(PAddr(0), word);
    t.pc = CODE;
    Interpreter::new(space.clone(), Arc::new(Still)).run(t, 1)
}

/// Runs one instruction that must not fault.
pub fn run(t: &mut ThreadContext, instruction: (u32, &str)) {
    let exit = run_in(&space(), t, instruction);
    assert_eq!(exit, Exit::Preempted, "{}", instruction.1);
}

fn registers(x: &[u64]) -> ThreadContext {
    let mut t = ThreadContext::default();
    t.x[..x.len()].copy_from_slice(x);
    t
}

/// X0 to X3 before, X0 after.
#[track_caller]
fn gives(instruction: (u32, &str), before: [u64; 4], after: u64) {
    let mut t = registers(&before);
    run(&mut t, instruction);
    assert_eq!(t.x[0], after, "{}: {:#x}", instruction.1, t.x[0]);
    assert_eq!((&t.x[1..4], t.nzcv, t.pc), (&before[1..], 0, CODE + 4), "{}", instruction.1);
}

/// X1, X2 and NZCV before, X0 and NZCV after.
#[track_caller]
fn flags(instruction: (u32, &str), before: (u64, u64, u32), after: (u64, u32)) {
    let mut t = registers(&[0, before.0, before.1]);
    t.nzcv = before.2 << 28;
    run(&mut t, instruction);
    assert_eq!((t.x[0], t.nzcv >> 28), after, "{}: {:#x}", instruction.1, t.x[0]);
}

#[test]
fn additions_and_their_flags() {
    let max = u64::MAX;
    flags((0x2b020020, "adds w0, w1, w2"), (0xffff_ffff_7fff_ffff, 1, 0), (0x8000_0000, 0b1001));
    flags((0xab020020, "adds x0, x1, x2"), (max, 1, 0), (0, 0b0110));
    flags((0xab020020, "adds x0, x1, x2"), (1 << 63, 1 << 63, 0), (0, 0b0111));
    flags((0xeb020020, "subs x0, x1, x2"), (5, 5, 0), (0, 0b0110));
    flags((0xeb020020, "subs x0, x1, x2"), (3, 5, 0), (max - 1, 0b1000));
    flags((0x6b020020, "subs w0, w1, w2"), (0x8000_0000, 1, 0), (0x7fff_ffff, 0b0011));
    flags((0xf1400420, "subs x0, x1, #1, lsl #12"), (0x1000, 0, 0), (0, 0b0110));
    flags((0xba020020, "adcs x0, x1, x2"), (max, 0, 0b0010), (0, 0b0110));
    flags((0xfa020020, "sbcs x0, x1, x2"), (5, 5, 0), (max, 0b1000));
    flags((0x7a020020, "sbcs w0, w1, w2"), (5, 5, 0b0010), (0, 0b0110));
    gives((0x0b821020, "add w0, w1, w2, asr #4"), [0, 1, 0x8000_0000, 0], 0xf800_0001);
    gives((0x8b22c820, "add x0, x1, w2, sxtw #2"), [0, 0x1000, 0xffff_ffff, 0], 0xffc);
    gives((0x8b221020, "add x0, x1, w2, uxtb #4"), [0, 1, 0x1ff, 0], 0xff1);
    gives((0xcb02fc20, "sub x0, x1, x2, lsl #63"), [0, 0, 1, 0], 1 << 63);
    let mut t = ThreadContext { sp: 0x8000, ..Default::default() };
    run(&mut t, (0xd10083ff, "sub sp, sp, #0x20"));
    run(&mut t, (0x910007e0, "add x0, sp, #1"));
    assert_eq!((t.sp, t.x[0]), (0x7fe0, 0x7fe1));
}

#[test]
fn logic_and_its_flags() {
    let max = u64::MAX;
    gives((0x9200f020, "and x0, x1, #0x5555555555555555"), [0, 0xff, 0, 0], 0x55);
    gives((0x320107e0, "orr w0, wzr, #0x80000001"), [0; 4], 0x8000_0001);
    gives((0xd2103c20, "eor x0, x1, #0xffff0000ffff0000"), [0, max, 0, 0], 0xffff_0000_ffff);
    gives((0x927ff820, "and x0, x1, #0xfffffffffffffffe"), [0, max, 0, 0], max - 1);
    gives((0x9203c820, "and x0, x1, #0xe0e0e0e0e0e0e0e0"), [0, max, 0, 0], 0xe0e0_e0e0_e0e0_e0e0);
    gives((0x2ae22020, "orn w0, w1, w2, ror #8"), [0, 0, 0x1234_5678, 0], 0x87ed_cba9);
    gives((0xca220020, "eon x0, x1, x2"), [0, 0xff, 0x0f, 0], !0xf0);
    flags((0xea220020, "bics x0, x1, x2"), (0xf0, 0xf0, 0b1011), (0, 0b0100));
    flags((0x6a020020, "ands w0, w1, w2"), (max, 0x8000_0000, 0b0111), (0x8000_0000, 0b1000));
    flags((0xf2410020, "ands x0, x1, #0x8000000000000000"), (max, 0, 0), (1 << 63, 0b1000));
}

#[test]
fn moves_and_bit_fields() {
    let max = u64::MAX;
    gives((0x12800000, "movn w0, #0"), [0; 4], 0xffff_ffff);
    gives((0x92a00020, "movn x0, #1, lsl #16"), [0; 4], 0xffff_ffff_fffe_ffff);
    gives((0xd2f579a0, "movz x0, #0xabcd, lsl #48"), [max, 0, 0, 0], 0xabcd << 48);
    let old = 0x1111_2222_3333_4444;
    gives((0xf2d7dde0, "movk x0, #0xbeef, lsl #32"), [old, 0, 0, 0], 0x1111_beef_3333_4444);
    gives((0x93442c20, "sbfx x0, x1, #4, #8"), [0, 0xf80, 0, 0], max - 7);
    gives((0xd3780c20, "ubfiz x0, x1, #8, #4"), [max, 0x1f, 0, 0], 0xf00);
    gives((0x33040c20, "bfi w0, w1, #28, #4"), [0xffff_ffff_0123_4567, 0xfa, 0, 0], 0xa123_4567);
    gives((0xb3483c20, "bfxil x0, x1, #8, #8"), [max, 0x1234, 0, 0], 0xffff_ffff_ffff_ff12);
    gives((0x937c0c20, "sbfiz x0, x1, #4, #4"), [0, 9, 0, 0], 0xffff_ffff_ffff_ff90);
    gives((0x131f7c20, "asr w0, w1, #31"), [0, 0x8000_0000, 0, 0], 0xffff_ffff);
    gives((0xd3410020, "lsl x0, x1, #63"), [0, 3, 0, 0], 1 << 63);
    gives((0x93407c20, "sxtw x0, w1"), [0, 0x8000_0000, 0, 0], 0xffff_ffff_8000_0000);
    gives(
        (0x93c22020, "extr x0, x1, x2, #8"),
        [0, 0xab, 0x1122_3344_5566_7788, 0],
        0xab11_2233_4455_6677,
    );
    gives((0x13811020, "ror w0, w1, #4"), [0, 1, 0, 0], 0x1000_0000);
    gives((0x10ffffe0, "adr x0, #-4"), [0; 4], CODE - 4);
    gives((0xf0000000, "adrp x0, #0x3000"), [0; 4], CODE + 0x3000);
}

/// The address of a program that is not in the first 4 GiB.
#[test]
fn addresses_have_64_bits() {
    let space = space();
    let code = 0x20_0000_0000;
    space.map(VAddr(code), PAddr(0), 0x1000, Permission::RX).unwrap();
    for (word, address) in [(0x10ffffe0_u32, code - 4), (0xb0ffffe0, code - 0x3000)] {
        space.memory().write(PAddr(0), word);
        let mut t = ThreadContext { pc: code, ..Default::default() };
        let exit = Interpreter::new(space.clone(), Arc::new(Still)).run(&mut t, 1);
        assert_eq!((exit, t.x[0]), (Exit::Preempted, address));
    }
}

#[test]
fn conditions() {
    let max = u64::MAX;
    flags((0xfa421025, "ccmp x1, x2, #5, ne"), (1, 2, 0b0100), (0, 5));
    flags((0xfa430820, "ccmp x1, #3, #0, eq"), (3, 0, 0b0100), (0, 0b0110));
    flags((0x3a42e020, "ccmn w1, w2, #0, al"), (0xffff_ffff, 1, 0), (0, 0b0110));
    gives((0x9a821020, "csel x0, x1, x2, ne"), [0, 1, 2, 0], 1);
    gives((0x9a9f07e0, "cset x0, ne"), [0; 4], 1);
    gives((0x5a820020, "csinv w0, w1, w2, eq"), [0, 1, 0, 0], 0xffff_ffff);
    gives((0xda820420, "csneg x0, x1, x2, eq"), [0, 1, 5, 0], max - 4);
    // For each condition the values of NZCV that it holds for, as bits of a number.
    let holds: [u16; 16] = [
        0xf0f0, 0x0f0f, 0xcccc, 0x3333, 0xff00, 0x00ff, 0xaaaa, 0x5555, 0x0c0c, 0xf3f3, 0xaa55,
        0x55aa, 0x0a05, 0xf5fa, 0xffff, 0xffff,
    ];
    for (code, holds) in (0..).zip(holds) {
        for nzcv in 0..16 {
            let t = ThreadContext { nzcv: nzcv << 28, ..Default::default() };
            assert_eq!(condition(&t, code), holds >> nzcv & 1 == 1, "{code} with {nzcv:#06b}");
        }
    }
}

#[test]
fn multiplication_division_and_shifts() {
    let max = u64::MAX;
    gives((0x9ac20820, "udiv x0, x1, x2"), [9, 7, 0, 0], 0);
    gives((0x9ac20c20, "sdiv x0, x1, x2"), [0, 1 << 63, max, 0], 1 << 63);
    gives((0x1ac20c20, "sdiv w0, w1, w2"), [0, 0x8000_0000, 0xffff_ffff, 0], 0x8000_0000);
    gives((0x1ac20c20, "sdiv w0, w1, w2"), [0, 0xffff_fff9, 2, 0], 0xffff_fffd);
    gives((0x9b020c20, "madd x0, x1, x2, x3"), [0, 3, 5, 7], 22);
    gives((0x1b028c20, "msub w0, w1, w2, w3"), [0, 3, 5, 7], 0xffff_fff8);
    gives((0x9b220c20, "smaddl x0, w1, w2, x3"), [0, 0xffff_ffff, 2, 3], 1);
    gives((0x9ba28c20, "umsubl x0, w1, w2, x3"), [0, 0xffff_ffff, 2, 0], 0xffff_fffe_0000_0002);
    gives((0x9b427c20, "smulh x0, x1, x2"), [0, max, 1, 0], max);
    gives((0x9bc27c20, "umulh x0, x1, x2"), [0, max, max, 0], max - 1);
    gives((0x1ac22020, "lsl w0, w1, w2"), [0, 1, 33, 0], 2);
    gives((0x9ac22c20, "ror x0, x1, x2"), [0, 0x1f, 68, 0], 0xf000_0000_0000_0001);
    gives((0x9ac22820, "asr x0, x1, x2"), [0, 1 << 63, 62, 0], max - 1);
}

#[test]
fn bits_and_bytes() {
    let bytes = 0x0102_0304_0506_0708;
    gives((0x5ac00020, "rbit w0, w1"), [0, 1, 0, 0], 0x8000_0000);
    gives((0xdac00c20, "rev x0, x1"), [0, bytes, 0, 0], 0x0807_0605_0403_0201);
    gives((0xdac00820, "rev32 x0, x1"), [0, bytes, 0, 0], 0x0403_0201_0807_0605);
    gives((0xdac00420, "rev16 x0, x1"), [0, bytes, 0, 0], 0x0201_0403_0605_0807);
    gives((0x5ac00820, "rev w0, w1"), [0, bytes, 0, 0], 0x0807_0605);
    gives((0x5ac01020, "clz w0, w1"), [0, 0xf << 32, 0, 0], 32);
    gives((0xdac01020, "clz x0, x1"), [0, 1, 0, 0], 63);
    gives((0xdac01420, "cls x0, x1"), [0, u64::MAX, 0, 0], 63);
    gives((0x5ac01420, "cls w0, w1"), [0, 0x4000_0000, 0, 0], 0);
    gives((0x5ac01420, "cls w0, w1"), [0, 0, 0, 0], 31);
    // The check values of both polynomials: the sum of "123456789".
    let digits = u64::from_le_bytes(*b"12345678");
    for (eight, one, sum) in [
        ((0x9ac14c00, "crc32x w0, w0, x1"), (0x1ac24000, "crc32b w0, w0, w2"), 0xcbf4_3926_u32),
        ((0x9ac15c00, "crc32cx w0, w0, x1"), (0x1ac25000, "crc32cb w0, w0, w2"), 0xe306_9283),
    ] {
        let mut t = registers(&[0xffff_ffff, digits, 0x39]);
        run(&mut t, eight);
        run(&mut t, one);
        assert_eq!(!t.x[0] as u32, sum);
    }
}

#[test]
fn flag_manipulation() {
    flags((0xba02042f, "rmif x1, #4, #15"), (0xa0, 0, 0b0101), (0, 0b1010));
    flags((0xba1f8421, "rmif x1, #63, #1"), (1 << 63, 0, 0b0100), (0, 0b0101));
    flags((0x3a00082d, "setf8 w1"), (0x80, 0, 0b0010), (0, 0b1011));
    flags((0x3a00482d, "setf16 w1"), (0x1_0000, 0, 0), (0, 0b0101));
    flags((0xd500401f, "cfinv"), (0, 0, 0b1010), (0, 0b1000));
    // A comparison that was not ordered, in both formats.
    flags((0xd500405f, "axflag"), (0, 0, 0b0011), (0, 0b0100));
    flags((0xd500403f, "xaflag"), (0, 0, 0b0100), (0, 0b0011));
}

/// Pointer authentication changes no pointer, and tags are 0.
#[test]
fn pointer_authentication_and_tags() {
    let pointer = 0x0f12_3456_789a_bcde;
    gives((0xdac10020, "pacia x0, x1"), [pointer, 5, 0, 0], pointer);
    gives((0xdac13fe0, "autdzb x0"), [pointer, 5, 0, 0], pointer);
    gives((0xdac143e0, "xpaci x0"), [pointer, 5, 0, 0], pointer);
    gives((0x9adf1020, "irg x0, x1"), [0, pointer, 0, 0], 0x0012_3456_789a_bcde);
    gives((0x9ac21420, "gmi x0, x1, x2"), [0, 0x30, 2, 0], 3);
    gives((0x91820c20, "addg x0, x1, #32, #3"), [0, 0x30, 0, 0], 0x50);
    gives((0x9ac20020, "subp x0, x1, x2"), [0, 0x0500_0000_0000_0010, 0x20, 0], u64::MAX - 15);
    let mut t = registers(&[0; 31]);
    for instruction in [
        (0xd503233f, "paciasp"),
        (0xd50323ff, "autibsp"),
        (0xd503245f, "bti c"),
        (0xd503203f, "yield"),
    ] {
        t.x[30] = pointer;
        run(&mut t, instruction);
        assert_eq!(t.x[30], pointer);
    }
}

#[track_caller]
fn jumps(instruction: (u32, &str), t: &ThreadContext, pc: u64, link: u64) {
    let mut t = t.clone();
    t.x[30] = 0x700;
    run(&mut t, instruction);
    assert_eq!((t.pc, t.x[30]), (pc, link), "{}", instruction.1);
}

#[test]
fn branches() {
    let mut t = registers(&[0, 0x4000, 1 << 40]);
    let (next, old) = (CODE + 4, 0x700);
    jumps((0x17fffffe, "b #-8"), &t, CODE - 8, old);
    jumps((0x94000040, "bl #0x100"), &t, CODE + 0x100, next);
    jumps((0xd61f0020, "br x1"), &t, 0x4000, old);
    jumps((0xd63f0020, "blr x1"), &t, 0x4000, next);
    jumps((0xd63f03c0, "blr x30"), &t, old, next);
    jumps((0xd65f03c0, "ret"), &t, old, old);
    jumps((0xd65f0020, "ret x1"), &t, 0x4000, old);
    jumps((0xd65f0bff, "retaa"), &t, old, old);
    jumps((0xd71f0822, "braa x1, x2"), &t, 0x4000, old);
    jumps((0xd63f083f, "blraaz x1"), &t, 0x4000, next);
    jumps((0xb4000040, "cbz x0, #8"), &t, CODE + 8, old);
    jumps((0xb5000040, "cbnz x0, #8"), &t, next, old);
    jumps((0x34ffffe2, "cbz w2, #-4"), &t, CODE - 4, old);
    jumps((0xb5000042, "cbnz x2, #8"), &t, CODE + 8, old);
    jumps((0xb7400082, "tbnz x2, #40, #16"), &t, CODE + 16, old);
    jumps((0xb6400082, "tbz x2, #40, #16"), &t, next, old);
    jumps((0x54000100, "b.eq #0x20"), &t, next, old);
    t.nzcv = 0b0100 << 28;
    jumps((0x54000100, "b.eq #0x20"), &t, CODE + 0x20, old);
}

#[test]
fn system_registers() {
    let mut t = registers(&[0, u64::MAX]);
    t.tpidrro_el0 = 0x1234;
    let mut read = |instruction, value| {
        run(&mut t, instruction);
        assert_eq!(t.x[0], value, "{}", instruction.1);
    };
    read((0xd53bd060, "mrs x0, tpidrro_el0"), 0x1234);
    read((0xd53be000, "mrs x0, cntfrq_el0"), 31_250_000);
    read((0xd53be020, "mrs x0, cntpct_el0"), 0x1234_5678_9abc);
    read((0xd53be040, "mrs x0, cntvct_el0"), 0x1234_5678_9abc);
    read((0xd53b00e0, "mrs x0, dczid_el0"), 4);
    for (write, back, value) in [
        ((0xd51bd041, "msr tpidr_el0, x1"), (0xd53bd040, "mrs x0, tpidr_el0"), u64::MAX),
        ((0xd51b4201, "msr nzcv, x1"), (0xd53b4200, "mrs x0, nzcv"), 0xf000_0000),
        ((0xd51b4401, "msr fpcr, x1"), (0xd53b4400, "mrs x0, fpcr"), 0x07c8_0000),
        ((0xd51b4421, "msr fpsr, x1"), (0xd53b4420, "mrs x0, fpsr"), 0x0800_009f),
    ] {
        run(&mut t, write);
        run(&mut t, back);
        assert_eq!(t.x[0], value, "{}", back.1);
    }
    let refused = (0xd5380000, "mrs x0, midr_el1");
    assert_eq!(run_in(&space(), &mut t, refused), Exit::Undefined(refused.0));
    assert_eq!(run_in(&space(), &mut t, (0xd4000541, "svc #0x2a")), Exit::Svc(0x2a));
    assert_eq!(t.pc, CODE + 4);
    assert_eq!(run_in(&space(), &mut t, (0xd4200020, "brk #1")), Exit::Breakpoint(1));
    assert_eq!(t.pc, CODE);
}

/// Runs one instruction on memory that holds `DATA + n` = n for 256 bytes, with X1 = `DATA` + 64.
#[track_caller]
fn on_memory(instruction: (u32, &str), t: &mut ThreadContext) -> AddressSpace {
    let space = space();
    let bytes: Vec<u8> = (0..=255).collect();
    space.copy_in(VAddr(DATA), &bytes).unwrap();
    t.x[1] = DATA + 64;
    let exit = run_in(&space, t, instruction);
    assert_eq!(exit, Exit::Preempted, "{}", instruction.1);
    space
}

#[test]
fn loads() {
    #[track_caller]
    fn loads(instruction: (u32, &str), value: u64, base: u64) {
        let mut t = registers(&[u64::MAX, 0, 0x40, 0xffff_ffff]);
        on_memory(instruction, &mut t);
        assert_eq!(
            (t.x[0], t.x[1]),
            (value, (DATA + 64).wrapping_add(base)),
            "{}: {:#x}",
            instruction.1,
            t.x[0]
        );
    }
    loads((0xf9400420, "ldr x0, [x1, #8]"), 0x4f4e_4d4c_4b4a_4948, 0);
    loads((0xb85fcc20, "ldr w0, [x1, #-4]!"), 0x3f3e_3d3c, 0u64.wrapping_sub(4));
    loads((0x78402420, "ldrh w0, [x1], #2"), 0x4140, 2);
    loads((0x3863c820, "ldrb w0, [x1, w3, sxtw]"), 0x3f, 0);
    loads((0x38a26820, "ldrsb x0, [x1, x2]"), 0xffff_ffff_ffff_ff80, 0);
    loads((0x38e26820, "ldrsb w0, [x1, x2]"), 0xffff_ff80, 0);
    loads((0x79808020, "ldrsh x0, [x1, #64]"), 0xffff_ffff_ffff_8180, 0);
    loads((0xb9804020, "ldrsw x0, [x1, #64]"), 0xffff_ffff_8382_8180, 0);
    loads((0xf85ff020, "ldur x0, [x1, #-1]"), 0x4645_4443_4241_403f, 0);
    loads((0xb8401820, "ldtr w0, [x1, #1]"), 0x4443_4241, 0);
    loads((0x88dffc20, "ldar w0, [x1]"), 0x4342_4140, 0);
    loads((0xf8bfc020, "ldapr x0, [x1]"), 0x4746_4544_4342_4140, 0);
    loads((0xf87ffc20, "ldraa x0, [x1, #-8]!"), 0x3f3e_3d3c_3b3a_3938, 0u64.wrapping_sub(8));
    let mut t = ThreadContext::default();
    on_memory((0x69480c22, "ldpsw x2, x3, [x1, #64]"), &mut t);
    assert_eq!(t.x[2..4], [0xffff_ffff_8382_8180, 0xffff_ffff_8786_8584]);
    on_memory((0x28ff0c22, "ldp w2, w3, [x1], #-8"), &mut t);
    assert_eq!(t.x[1..4], [DATA + 56, 0x4342_4140, 0x4746_4544]);
    on_memory((0xadff0c22, "ldp q2, q3, [x1, #-32]!"), &mut t);
    assert_eq!(t.x[1], DATA + 32);
    assert_eq!(t.v[3], 0x3f3e_3d3c_3b3a_3938_3736_3534_3332_3130);
    t.v[0] = u128::MAX;
    on_memory((0x7d400420, "ldr h0, [x1, #2]"), &mut t);
    assert_eq!(t.v[0], 0x4342);
    // Loads relative to the program are in its own page.
    let mut t = ThreadContext::default();
    let literal = (0x98000000, "ldrsw x0, #0");
    run(&mut t, literal);
    assert_eq!(t.x[0], sign_extend(literal.0.into(), 32));
}

#[test]
fn stores() {
    #[track_caller]
    fn stores(instruction: (u32, &str), at: u64, value: u128) {
        let mut t = registers(&[0x8877_6655_4433_2211, 0, 0xffee_ddcc_bbaa_9988]);
        t.v[0] = 0x0123_4567_89ab_cdef_0011_2233_4455_6677;
        let space = on_memory(instruction, &mut t);
        let found = space.read::<u128>(VAddr(DATA + at)).unwrap();
        assert_eq!(found, value, "{}: {found:#x}", instruction.1);
    }
    stores((0x39000020, "strb w0, [x1]"), 64, 0x4f4e_4d4c_4b4a_4948_4746_4544_4342_4111);
    stores((0xb81fcc20, "str w0, [x1, #-4]!"), 60, 0x4b4a_4948_4746_4544_4342_4140_4433_2211);
    stores((0xa9010820, "stp x0, x2, [x1, #16]"), 80, 0xffee_ddcc_bbaa_9988_8877_6655_4433_2211);
    stores((0x3c810420, "str q0, [x1], #16"), 64, 0x0123_4567_89ab_cdef_0011_2233_4455_6677);
    stores((0x889ffc20, "stlr w0, [x1]"), 64, 0x4f4e_4d4c_4b4a_4948_4746_4544_4433_2211);
    stores((0xd50b7421, "dc zva, x1"), 112, 0);
    stores((0xd9601820, "stzg x0, [x1, #16]"), 80, 0);
    stores((0x69000820, "stgp x0, x2, [x1]"), 64, 0xffee_ddcc_bbaa_9988_8877_6655_4433_2211);
}

#[test]
fn a_store_over_two_pages_is_done_whole_or_not_at_all() {
    let space = space();
    let mut t = registers(&[u64::MAX, DATA + 0x1ff8, u64::MAX]);
    let fault = |address, kind| Exit::MemoryFault(Fault { address: VAddr(address), kind });
    let before = t.clone();
    let exit = run_in(&space, &mut t, (0xa8810820, "stp x0, x2, [x1], #16"));
    assert_eq!(exit, fault(DATA + 0x2000, FaultKind::Write));
    assert_eq!(space.read(VAddr(DATA + 0x1ff8)), Ok(0_u64));
    assert_eq!((t.x, t.pc), (before.x, CODE));
    t.x[1] = DATA + 0x2ff8;
    let exit = run_in(&space, &mut t, (0xf8408c20, "ldr x0, [x1, #8]!"));
    assert_eq!(exit, fault(DATA + 0x3000, FaultKind::Read));
    assert_eq!(t.x[..2], [u64::MAX, DATA + 0x2ff8]);
}

#[test]
fn exclusive_accesses() {
    let space = space();
    space.write(VAddr(DATA), [5_u64, 6]).unwrap();
    let mut t = registers(&[0, DATA, 7, 8, 9]);
    let store = (0xc8007c22, "stxr w0, x2, [x1]");
    run_in(&space, &mut t, store);
    assert_eq!((t.x[0], space.read(VAddr(DATA))), (1, Ok(5_u64)), "nothing is marked");
    run_in(&space, &mut t, (0xc85ffc24, "ldaxr x4, [x1]"));
    run_in(&space, &mut t, store);
    assert_eq!((t.x[4], t.x[0], space.read(VAddr(DATA))), (5, 0, Ok(7_u64)));
    run_in(&space, &mut t, store);
    assert_eq!(t.x[0], 1, "a store takes the mark away");
    run_in(&space, &mut t, (0xc85f7c24, "ldxr x4, [x1]"));
    space.write(VAddr(DATA), 1_u64).unwrap();
    run_in(&space, &mut t, store);
    assert_eq!((t.x[0], space.read(VAddr(DATA))), (1, Ok(1_u64)), "another thread wrote");
    run_in(&space, &mut t, (0xc85f7c24, "ldxr x4, [x1]"));
    run_in(&space, &mut t, (0xd5033f5f, "clrex"));
    run_in(&space, &mut t, store);
    assert_eq!(t.x[0], 1);
    run_in(&space, &mut t, (0xc85f7c24, "ldxr x4, [x1]"));
    run_in(&space, &mut t, (0x88007c22, "stxr w0, w2, [x1]"));
    assert_eq!(t.x[0], 1, "another size");
    run_in(&space, &mut t, (0xc85f7c24, "ldxr x4, [x1]"));
    t.x[1] += 8;
    run_in(&space, &mut t, store);
    t.x[1] -= 8;
    assert_eq!((t.x[0], space.read(VAddr(DATA))), (1, Ok([1_u64, 6])), "another address");
    run_in(&space, &mut t, (0xc87f9424, "ldaxp x4, x5, [x1]"));
    run_in(&space, &mut t, (0xc8208c22, "stlxp w0, x2, x3, [x1]"));
    assert_eq!((t.x[4], t.x[5], t.x[0]), (1, 6, 0));
    assert_eq!(space.read(VAddr(DATA)), Ok([7_u64, 8]));
    t.x[1] += 4;
    let unaligned = Fault { address: VAddr(DATA + 4), kind: FaultKind::Unaligned };
    let exit = run_in(&space, &mut t, (0xc85f7c24, "ldxr x4, [x1]"));
    assert_eq!(exit, Exit::MemoryFault(unaligned));
}

#[test]
fn atomic_operations() {
    /// Memory, X2 (the operand), X0 (what was loaded), and memory after.
    #[track_caller]
    fn atomic(instruction: (u32, &str), memory: u64, operand: u64, loaded: u64, after: u64) {
        let space = space();
        space.write(VAddr(DATA), memory).unwrap();
        let mut t = registers(&[0, DATA, operand, 0x33]);
        assert_eq!(run_in(&space, &mut t, instruction), Exit::Preempted, "{}", instruction.1);
        let found = (t.x[0], space.read::<u64>(VAddr(DATA)).unwrap());
        assert_eq!(found, (loaded, after), "{}: {found:x?}", instruction.1);
    }
    let max = u64::MAX;
    atomic((0xb8e20020, "ldaddal w2, w0, [x1]"), max, 2, 0xffff_ffff, 0xffff_ffff_0000_0001);
    atomic((0xf8221020, "ldclr x2, x0, [x1]"), 0xff, 0x0f, 0xff, 0xf0);
    atomic((0x38222020, "ldeorb w2, w0, [x1]"), 0x1ff, 0x10f, 0xff, 0x1f0);
    atomic((0xf8a23020, "ldseta x2, x0, [x1]"), 0xf0, 0x0f, 0xf0, 0xff);
    atomic((0x78224020, "ldsmaxh w2, w0, [x1]"), 0x8000, 1, 0x8000, 1);
    atomic((0xf8225020, "ldsmin x2, x0, [x1]"), 1, max, 1, max);
    atomic((0xf8626020, "ldumaxl x2, x0, [x1]"), 1, max, 1, max);
    atomic((0x38227020, "lduminb w2, w0, [x1]"), 0x1_80, 0xff01, 0x80, 0x101);
    atomic((0xf8e28020, "swpal x2, x0, [x1]"), 5, 6, 5, 6);
    atomic((0xf822003f, "stadd x2, [x1]"), 5, 6, 0, 11);

    let space = space();
    space.write(VAddr(DATA), [1_u64, 2]).unwrap();
    let mut t = registers(&[1, DATA, 3, 4, 5, 6]);
    run_in(&space, &mut t, (0xc8e0fc22, "casal x0, x2, [x1]"));
    assert_eq!((t.x[0], space.read(VAddr(DATA))), (1, Ok(3_u64)));
    run_in(&space, &mut t, (0xc8a07c24, "cas x0, x4, [x1]"));
    assert_eq!((t.x[0], space.read(VAddr(DATA))), (3, Ok(3_u64)), "it was not 1");
    (t.x[6], t.x[7]) = (3, 2);
    run_in(&space, &mut t, (0x48267c24, "casp x6, x7, x4, x5, [x1]"));
    assert_eq!((t.x[6], t.x[7], space.read(VAddr(DATA))), (3, 2, Ok([5_u64, 6])));
    run_in(&space, &mut t, (0x08267c22, "casp w6, w7, w2, w3, [x1]"));
    assert_eq!((t.x[6], t.x[7], space.read(VAddr(DATA))), (5, 0, Ok([5_u64, 6])));
}

#[test]
fn unaligned_lse2_ldar_stlr_cas_and_atomic_ops_work() {
    let space = space();
    for addr in [DATA + 0x5f1, DATA + 0x5fc, DATA + 0xffd] {
        // STLR X2, [X1] and LDAR X0, [X1] + LDAPR X3, [X1]
        let mut t = registers(&[0, addr, 0x1122_3344_5566_7788, 0]);
        assert_eq!(run_in(&space, &mut t, (0xc89ffc22, "stlr x2, [x1]")), Exit::Preempted);
        assert_eq!(run_in(&space, &mut t, (0xc8dffc20, "ldar x0, [x1]")), Exit::Preempted);
        assert_eq!(run_in(&space, &mut t, (0xf8bfc023, "ldapr x3, [x1]")), Exit::Preempted);
        assert_eq!((t.x[0], t.x[3]), (0x1122_3344_5566_7788, 0x1122_3344_5566_7788));

        // CASAL X0, X4, [X1] (matches) and LDADDAL X5, X6, [X1] + SWPAL X7, X8, [X1]
        t.x[4] = 0x1000;
        t.x[5] = 0x234;
        t.x[7] = 0x5555_6666_7777_8888;
        assert_eq!(run_in(&space, &mut t, (0xc8e0fc24, "casal x0, x4, [x1]")), Exit::Preempted);
        assert_eq!((t.x[0], space.read::<u64>(VAddr(addr))), (0x1122_3344_5566_7788, Ok(0x1000)));
        assert_eq!(run_in(&space, &mut t, (0xf8e50026, "ldaddal x5, x6, [x1]")), Exit::Preempted);
        assert_eq!((t.x[6], space.read::<u64>(VAddr(addr))), (0x1000, Ok(0x1234)));
        assert_eq!(run_in(&space, &mut t, (0xf8e78028, "swpal x7, x8, [x1]")), Exit::Preempted);
        assert_eq!((t.x[8], space.read::<u64>(VAddr(addr))), (0x1234, Ok(0x5555_6666_7777_8888)));

        // CASP W2, W3, W4, W5, [X1] (8-byte pair at unaligned address)
        (t.x[2], t.x[3], t.x[4], t.x[5]) = (0x7777_8888, 0x5555_6666, 0xaaaa_bbbb, 0xcccc_dddd);
        assert_eq!(
            run_in(&space, &mut t, (0x08227c24, "casp w2, w3, w4, w5, [x1]")),
            Exit::Preempted
        );
        assert_eq!(
            (t.x[2], t.x[3], space.read::<u64>(VAddr(addr))),
            (0x7777_8888, 0x5555_6666, Ok(0xcccc_dddd_aaaa_bbbb))
        );
    }
}

/// Two cores add to one number, one with LDADD and the other with an exclusive pair.
#[test]
fn atomic_operations_of_two_cores_all_count() {
    let space = space();
    let program: [(u32, &str); 8] = [
        (0xf8220025, "ldadd x2, x5, [x1]"),
        (0xc85f7c23, "ldxr x3, [x1]"),
        (0x91000463, "add x3, x3, #1"),
        (0xc8047c23, "stxr w4, x3, [x1]"),
        (0x35ffffa4, "cbnz w4, #-12"),
        (0xd1000400, "sub x0, x0, #1"),
        (0xb5ffff40, "cbnz x0, #-24"),
        (0xd4000001, "svc #0"),
    ];
    for (n, (word, _)) in program.into_iter().enumerate() {
        space.memory().write(PAddr(4 * n as u64), word);
    }
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                let mut t = registers(&[5000, DATA, 1]);
                t.pc = CODE;
                let mut cpu = Interpreter::new(space.clone(), Arc::new(Still));
                assert_eq!(cpu.run(&mut t, u64::MAX), Exit::Svc(0));
            });
        }
    });
    assert_eq!(space.read(VAddr(DATA)), Ok(20000_u64));
}

#[test]
fn structures() {
    let mut t = ThreadContext::default();
    on_memory((0x0cdf0020, "ld4 { v0.8b, v1.8b, v2.8b, v3.8b }, [x1], #32"), &mut t);
    assert_eq!((t.v[0], t.v[3]), (0x5c58_5450_4c48_4440, 0x5f5b_5753_4f4b_4743));
    assert_eq!(t.x[1], DATA + 96);
    on_memory((0x4c40ac3f, "ld1 { v31.2d, v0.2d }, [x1]"), &mut t);
    assert_eq!(t.v[31], 0x4f4e_4d4c_4b4a_4948_4746_4544_4342_4140);
    assert_eq!(t.v[0], 0x5f5e_5d5c_5b5a_5958_5756_5554_5352_5150);
    on_memory((0x4d604820, "ld2 { v0.h, v1.h }[5], [x1]"), &mut t);
    assert_eq!(t.v[0], 0x5f5e_5d5c_4140_5958_5756_5554_5352_5150);
    assert_eq!(t.v[1] >> 80 & 0xffff, 0x4342);
    on_memory((0x0d40e820, "ld3r { v0.2s, v1.2s, v2.2s }, [x1]"), &mut t);
    assert_eq!(t.v[2], 0x4b4a_4948_4b4a_4948);
    t.x[2] = 7;
    let space = on_memory((0x0d828420, "st1 { v0.d }[0], [x1], x2"), &mut t);
    assert_eq!(space.read(VAddr(DATA + 64)), Ok(0x4342_4140_4342_4140_u64));
    assert_eq!(t.x[1], DATA + 71);
    (t.v[5], t.v[6], t.v[7]) = (1 << 32, 3 << 32 | 2, 5 << 32 | 4);
    let space = on_memory((0x0c004825, "st3 { v5.2s, v6.2s, v7.2s }, [x1]"), &mut t);
    assert_eq!(space.read(VAddr(DATA + 64)), Ok([0_u32, 2, 4, 1, 3, 5]));
}

#[test]
fn a_run_ends_with_what_the_kernel_has_to_do() {
    let memory = PhysicalMemory::new(0x1000);
    for (n, word) in [0xd503_201f_u32, 0xd400_0541, 0xd420_0020].into_iter().enumerate() {
        memory.write(PAddr(4 * n as u64), word);
    }
    let space = AddressSpace::new(memory, 39);
    space.map(VAddr(0x1000), PAddr(0), 0x1000, Permission::RX).unwrap();
    let mut cpu = Interpreter::new(space, Arc::new(Still));
    let mut thread = ThreadContext { pc: 0x1000, ..Default::default() };
    assert_eq!(cpu.run(&mut thread, 1), Exit::Preempted);
    assert_eq!((cpu.run(&mut thread, 10), thread.pc), (Exit::Svc(0x2a), 0x1008));
    assert_eq!((cpu.run(&mut thread, 10), thread.pc), (Exit::Breakpoint(1), 0x1008));
    cpu.halt().request();
    assert_eq!(cpu.run(&mut thread, 10), Exit::Preempted);
    thread.pc = 0x2000;
    let fault = Fault { address: VAddr(0x2000), kind: FaultKind::Execute };
    assert_eq!(cpu.run(&mut thread, 10), Exit::MemoryFault(fault));
}

/// Words of every operation with random fields, registers and flags. What the decoder knows is done, but for register
/// numbers for which the manual fixes no result. Random system registers are nearly all ones that a program has not.
#[test]
fn every_operation_is_written() {
    let space = space();
    let mut cpu = Interpreter::new(space, Arc::new(Still));
    let mut state = 1_u64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut done = std::collections::HashMap::new();
    let patterns: Vec<_> = crate::patterns().collect();
    for (_, mask, value) in (0..2000).flat_map(|_| &patterns) {
        let word = random() as u32 & !mask | value;
        if decode(word).is_none() {
            continue;
        }
        let mut t = ThreadContext {
            sp: DATA + 0x800,
            pc: CODE,
            nzcv: random() as u32 & 0xf000_0000,
            fpcr: random() as u32 & 0x07c8_0000,
            ..Default::default()
        };
        // Half of the registers are addresses that can be used, and the others are anything.
        t.x = std::array::from_fn(|_| match random() {
            value if value & 1 == 0 => DATA + (value >> 8 & 0xff0),
            value => value,
        });
        t.v = std::array::from_fn(|_| u128::from(random()) << 64 | u128::from(random()));
        let count = done.entry(decode(word).unwrap()).or_insert(0);
        match cpu.step(&mut t, word) {
            Err(Exit::Undefined(_)) => {}
            _ => *count += 1,
        }
    }
    done.retain(|op, count| *count == 0 && !matches!(op, Op::Mrs | Op::Msr));
    assert!(done.is_empty(), "{:?}", done.keys());
}
