//! The recompiler against the interpreter, with programs that are made here.
#![cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "android")
    )
))]

mod made;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use made::Still;
use nx2_cpu::{Cpu, Exit, Interpreter, Op, ThreadContext};
use nx2_jit::{Jit, Options};
use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
use nx2_types::{PAddr, VAddr};

const CODE: u64 = 0x1000;
const DATA: u64 = 0x2000;

/// It makes blocks again as soon as they have run once.
fn jit() -> Jit {
    with(1, false)
}

fn with(often: u32, check: bool) -> Jit {
    let options = Options { often, check, fast_fp: false, ..Default::default() };
    Jit::new(options).expect("a processor that the recompiler is for")
}

/// A page of code, and one of data.
fn space_with(code: &[u32]) -> AddressSpace {
    let space = AddressSpace::new(PhysicalMemory::new(0x2000), 39);
    space.map(VAddr(CODE), PAddr(0), 0x1000, Permission::RX).unwrap();
    space.map(VAddr(DATA), PAddr(0x1000), 0x1000, Permission::RW).unwrap();
    write(&space, 0, code);
    space
}

/// 16 KiB-aligned code and data regions so fastmem maps them directly on both 4 KiB and 16 KiB hosts.
fn space_with_16k(code: &[u32]) -> (AddressSpace, u64, u64) {
    const CODE_16K: u64 = 0x4000;
    const DATA_16K: u64 = 0x8000;
    let space = AddressSpace::new(PhysicalMemory::new(0x8000), 39);
    space.map(VAddr(CODE_16K), PAddr(0), 0x4000, Permission::RX).unwrap();
    space.map(VAddr(DATA_16K), PAddr(0x4000), 0x4000, Permission::RW).unwrap();
    write(&space, 0, code);
    (space, CODE_16K, DATA_16K)
}

fn write(space: &AddressSpace, at: u64, code: &[u32]) {
    (0..).zip(code).for_each(|(n, &word)| space.memory().write(PAddr(at + 4 * n), word));
}

fn at(pc: u64) -> ThreadContext {
    ThreadContext { pc, ..Default::default() }
}

#[test]
fn made_blocks_do_the_same_as_in_the_interpreter() {
    let mut sums = made::Sums::default();
    made::compare(&jit(), &made::made(1, 4000), &mut sums);
    assert!(sums.wrong.is_empty(), "{sums}");
}

#[test]
fn made_programs_do_the_same_as_in_the_interpreter() {
    let mut sums = made::Sums::default();
    for often in [0, 1, 2, 7] {
        made::compare_programs(&with(often, false), &made::programs(1, 2000), &mut sums);
        made::compare_programs(&with(often, false), &made::loops(1, 2000), &mut sums);
    }
    assert!(sums.wrong.is_empty(), "{sums}");
}

#[test]
fn a_fault_and_a_watched_page_are_as_in_the_interpreter() {
    // str x1, [x0]; adds x5, x1, x1; ldr x2, [x0]; ldr x3, [x4, #8]; brk #0
    let code = [0xf900_0001, 0xab01_0025, 0xf940_0002, 0xf940_0483, 0xd420_0000];
    let run = |core: &dyn Fn(&AddressSpace) -> Box<dyn Cpu>| {
        let space = space_with(&code);
        let mut cpu = core(&space);
        let pages = PAddr(0x1000)..PAddr(0x2000);
        space.memory().tracker().watch(pages.clone());
        let mut t = at(CODE);
        (t.x[0], t.x[1], t.x[4]) = (DATA, 1 << 63, 0x7000);
        let exit = cpu.run(&mut t, 100);
        let mut written = Vec::new();
        space.memory().tracker().take_written(pages, |page| written.push(page));
        (exit, t.pc, t.x, t.nzcv, written.len())
    };
    let expected = run(&|space| Box::new(Interpreter::new(space.clone(), Arc::new(Still))));
    assert!(matches!(expected, (Exit::MemoryFault(_), 0x100c, _, 0x7000_0000, 1)), "{expected:?}");
    assert_eq!(run(&|space| jit().core(space, Arc::new(Still))), expected);
}

/// Each kind and size of atomic access: one that works, one after another exchange there, and where it is not allowed.
#[test]
fn atomic_accesses_are_as_in_the_interpreter() {
    let mut words = Vec::new();
    for size in 0..4 {
        // CASAL w3, w1, [x0], and LDADDAL, LDCLRAL, LDEORAL, LDSETAL, LDSMAXAL and SWPAL w3, w1, [x0], and without a result
        words.push(0x08e3_fc01 | size << 30);
        for kind in [0, 1, 2, 3, 4, 8] {
            words.push(0x38e3_0001 | size << 30 | kind << 12);
            words.push(0x38e3_001f | size << 30 | kind << 12);
        }
    }
    let exclusive = |size: u32| [0x085f_fc02 | size << 30, 0x0804_fc01 | size << 30];
    let mut programs: Vec<Vec<u32>> = words.into_iter().map(|word| vec![word]).collect();
    for size in 0..4 {
        let [load, store] = exclusive(size);
        programs.push(vec![load, store]);
        programs.push(vec![load, store, store]);
        // An exchange in between, which writes the same value, another address, and another size.
        programs.push(vec![load, 0x38ff_1005 | size << 30, store]);
        programs.push(vec![load, 0x9100_2000, store]);
        // CAS w5, w1, [x0], which finds another value.
        programs.push(vec![load, 0x08a5_7c01 | size << 30, store]);
        programs.push(vec![load, exclusive((size + 1) % 4)[1]]);
    }
    let run = |core: &dyn Fn(&AddressSpace) -> Box<dyn Cpu>,
               code: &[u32],
               start: &dyn Fn(&mut ThreadContext),
               watched: bool| {
        let mut code = code.to_vec();
        code.push(0xd420_0000);
        let space = space_with(&code);
        for n in 0..0x200 {
            space.memory().write(PAddr(0x1000 + 8 * n), 0x1122_3344_5566_7788_u64);
        }
        let pages = PAddr(0x1000)..PAddr(0x2000);
        if watched {
            space.memory().tracker().watch(pages.clone());
        }
        let mut t = at(CODE);
        (t.x[2], t.x[3], t.x[4], t.x[5]) = (2, 0x5566_7788, 4, 5);
        t.x[1] = 0xfedc_ba98_7654_3210;
        start(&mut t);
        let mut cpu = core(&space);
        let exit = cpu.run(&mut t, 100);
        let mut written = 0;
        space.memory().tracker().take_written(pages, |_| written += 1);
        // No version is left behind as taken.
        assert!(space.versions().iter().all(|version| version.0.load(Ordering::SeqCst) & 1 == 0));
        let all: Vec<u64> =
            (0..0x200).map(|n| space.memory().read(PAddr(0x1000 + 8 * n))).collect();
        (exit, t.pc, t.x, t.nzcv, written, all)
    };
    let jit = jit();
    for code in &programs {
        for (x0, x3) in [
            (DATA, 0x5566_7788),
            (DATA + 8, 0x1122_3344_5566_7788),
            (DATA + 1, 3),
            (CODE, 0),
            (0x9000, 0),
        ] {
            for watched in [false, true] {
                let start =
                    |t: &mut ThreadContext| (t.x[0], t.x[3], t.nzcv) = (x0, x3, 0x9000_0000);
                let expected = run(
                    &|space| Box::new(Interpreter::new(space.clone(), Arc::new(Still))),
                    code,
                    &start,
                    watched,
                );
                let found = run(&|space| jit.core(space, Arc::new(Still)), code, &start, watched);
                assert_eq!(found, expected, "{code:08x?} at {x0:x}");
            }
        }
    }
}

/// LD1 to LD4 and ST1 to ST4 of whole registers and of elements, with registers that go on behind V31, and loads that end
/// behind the last page.
#[test]
fn structures_are_as_in_the_interpreter() {
    let mut words = Vec::new();
    for q in 0..2 {
        for load in 0..2 {
            for low in 0..64 {
                // The kind and the size, and for elements the kind with its number: x0 is the base, V30 the first one.
                words.push(0x0c00_001e | q << 30 | load << 22 | low << 10);
                words.push(0x0c9f_001e | q << 30 | load << 22 | low << 10);
                for two in 0..2 {
                    words.push(0x0d00_001e | q << 30 | load << 22 | two << 21 | low << 10);
                    words.push(0x0d82_001e | q << 30 | load << 22 | two << 21 | low << 10);
                }
            }
        }
    }
    let run = |cpu: &mut dyn Cpu, space: &AddressSpace, x0: u64| {
        for n in 0..0x1000 {
            space.memory().write(PAddr(0x1000 + n), (n * 7 + n / 256) as u8);
        }
        let mut t = at(CODE);
        (t.x[0], t.x[2]) = (x0, 0x123);
        (0..32).for_each(|n| t.v[n] = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10 * (n as u128 + 1));
        let exit = cpu.run(&mut t, 10);
        let memory: Vec<u8> = (0..0x1000).map(|n| space.memory().read(PAddr(0x1000 + n))).collect();
        (exit, t.pc, t.x, t.v, memory)
    };
    let mut known = 0;
    let jit = jit();
    for &word in words.iter().filter(|&&word| nx2_cpu::decode(word).is_some()) {
        let space = space_with(&[word, 0xd420_0000]);
        let mut interpreter = Interpreter::new(space.clone(), Arc::new(Still));
        let mut core = jit.core(&space, Arc::new(Still));
        for x0 in [DATA, DATA + 0x33, DATA + 0xffb] {
            // What a store leaves in the page when the next one faults is open.
            if x0 == DATA + 0xffb && word >> 22 & 1 == 0 {
                continue;
            }
            let expected = run(&mut interpreter, &space, x0);
            known += usize::from(expected.0 == Exit::Breakpoint(0));
            assert_eq!(run(&mut *core, &space, x0), expected, "{word:08x} at {x0:x}");
        }
    }
    assert!(known > 1000, "only {known} of them exist");
}

/// A function that calls itself 300 times, one that returns to another place, and calls that never return.
#[test]
fn returns_go_where_the_program_says() {
    let code = [
        0xd280_2580, // movz x0, #300
        0x9400_0007, // bl f
        0xf100_0421, // subs x1, x1, #1
        0x54ff_ffa1, // b.ne the start
        0x9400_000c, // bl g
        0xd420_0020, // brk #1
        0xd420_0040, // brk #2
        0xd503_201f, // nop
        0xb400_00c0, // f: cbz x0, the ret
        0xd100_0400, // sub x0, x0, #1
        0xf800_847e, // str x30, [x3], #8
        0x97ff_fffd, // bl f
        0xf85f_8c7e, // ldr x30, [x3, #-8]!
        0x9100_0442, // add x2, x2, #1
        0xd65f_03c0, // ret
        0xd503_201f, // nop
        0x9100_13de, // g: add x30, x30, #4
        0xd65f_03c0, // ret
    ];
    let mut t = at(CODE);
    (t.x[1], t.x[3]) = (300, DATA);
    let exit = jit().core(&space_with(&code), Arc::new(Still)).run(&mut t, u64::MAX);
    assert_eq!((exit, t.x[2], t.x[3]), (Exit::Breakpoint(2), 300 * 300, DATA));

    // bl to the next one; subs x1, x1, #1; b.ne the start; brk #0
    let code = [0x9400_0001, 0xf100_0421, 0x54ff_ffc1, 0xd420_0000];
    let mut t = at(CODE);
    t.x[1] = 500_000;
    let exit = jit().core(&space_with(&code), Arc::new(Still)).run(&mut t, u64::MAX);
    assert_eq!((exit, t.x[1], t.x[30]), (Exit::Breakpoint(0), 0, CODE + 4));
}

#[test]
fn no_address_leaves_the_address_space() {
    // ldr x1, [x0]; ldr x1, [x0, x2]; str x1, [x0, #-8]!; ldp x1, x3, [x0, #-16]
    for word in [0xf940_0001, 0xf862_6801, 0xf81f_8c01, 0xa97f_0c01] {
        let space = space_with(&[word, 0xd420_0000]);
        let jit = jit();
        let (mut cpu, mut other) =
            (jit.core(&space, Arc::new(Still)), Interpreter::new(space.clone(), Arc::new(Still)));
        for bit in 0..64 {
            for near in [-16_i64, -8, 0, 8] {
                let mut t = at(CODE);
                (t.x[0], t.x[1]) = ((1_u64 << bit).wrapping_add_signed(near), 7);
                let mut expected = t.clone();
                let exit = other.run(&mut expected, 9);
                assert_eq!(cpu.run(&mut t, 9), exit, "{word:#x} at bit {bit} and {near}");
                assert_eq!((t.pc, t.x), (expected.pc, expected.x));
            }
        }
    }
}

/// It can stop up to a block early, and has done something.
#[test]
fn the_budget_is_never_exceeded() {
    // add x0, x0, #1; add x1, x1, #1; cbnz x0, #-8
    let space = space_with(&[0x9100_0400, 0x9100_0421, 0xb5ff_ffc0]);
    let mut cpu = jit().core(&space, Arc::new(Still));
    for budget in 0..200 {
        let mut t = at(CODE);
        assert_eq!(cpu.run(&mut t, budget), Exit::Preempted);
        // Each round is three instructions, and x1 counts at the second one.
        let done = t.x[0] + 2 * t.x[1] - u64::from(t.pc == CODE + 8);
        assert!(done <= budget && done + 3 > budget, "{done} of {budget}");
        assert_eq!(t.pc, CODE + 4 * (done % 3));
    }
}

#[test]
fn what_is_not_translated_is_counted_by_name() {
    // add x0, x0, #1; isb; brk #3
    let space = space_with(&[0x9100_0400, 0xd503_3fdf, 0xd420_0060]);
    let jit = jit();
    let mut t = at(CODE);
    assert_eq!(jit.core(&space, Arc::new(Still)).run(&mut t, 9), Exit::Breakpoint(3));
    assert_eq!(jit.counts().interpreted(), [(Op::Barrier, 1)]);
}

/// Six cores run a loop that calls a function. Each time the function changes, no core runs the old one any more once it
/// has seen the change, as a program expects that does it with IC IVAU, a flag, and ISB behind the flag.
#[test]
fn six_cores_see_changed_code() {
    // The loop: ldar x3, [x0]; isb; bl 0x1100; ldar x4, [x0]; sub x4, x4, x3; cbnz x4, loop; cmp x2, x3; b.ge loop; brk #1
    // The function: movz x2, #N; ret
    let code = [
        0xc8df_fc03_u32,
        0xd503_3fdf,
        0x9400_003e,
        0xc8df_fc04,
        0xcb03_0084,
        0xb5ff_ff64,
        0xeb03_005f,
        0x54ff_ff2a,
        0xd420_0020,
    ];
    let function = |n: u32| 0xd280_0002 | n << 5;
    let space = space_with(&code);
    write(&space, 0x100, &[function(0), 0xd65f_03c0]);
    // The change: ic ivau, x0; brk #0
    write(&space, 0x200, &[0xd50b_7520, 0xd420_0000]);
    let (jit, stop) = (jit(), AtomicBool::new(false));
    std::thread::scope(|scope| {
        for _ in 0..6 {
            let mut cpu = jit.core(&space, Arc::new(Still));
            let stop = &stop;
            scope.spawn(move || {
                let mut t = at(CODE);
                t.x[0] = DATA;
                while !stop.load(Ordering::Relaxed) {
                    assert_eq!(cpu.run(&mut t, 1000), Exit::Preempted, "it ran an old function");
                }
            });
        }
        let mut cpu = jit.core(&space, Arc::new(Still));
        for n in 1..2000 {
            write(&space, 0x100, &[function(n)]);
            let before = jit.counts().blocks();
            let mut t = at(CODE + 0x200);
            t.x[0] = CODE + 0x100;
            assert_eq!(cpu.run(&mut t, 9), Exit::Breakpoint(0));
            space.write(VAddr(DATA), u64::from(n)).unwrap();
            // Until a core runs the new one, which has to be made for that.
            while jit.counts().blocks() == before {
                std::thread::yield_now();
            }
        }
        stop.store(true, Ordering::Relaxed);
    });
}

/// Numbers that are made in parts, also with a part that comes later, is for 32 bits, or follows another change.
#[test]
fn numbers_in_parts_are_right() {
    let movz = |d: u32, part: u32, n: u32| 0xd280_0000 | part << 21 | n << 5 | d;
    let movn = |d: u32, part: u32, n: u32| 0x9280_0000 | part << 21 | n << 5 | d;
    let movk = |d: u32, part: u32, n: u32| 0xf280_0000 | part << 21 | n << 5 | d;
    let short = |word: u32| word & 0x7fff_ffff;
    // add x3, x3, #1; adr x5, .; subs x9, x9, #1
    let (add, adr, count) = (0x9100_0463, 0x1000_0005, 0xf100_0529);
    let mut code = vec![movz(0, 0, 0x1234), movk(0, 1, 0x5678), movk(0, 3, 0x9abc), movk(0, 0, 1)];
    code.extend([movn(1, 2, 0xff), movk(1, 0, 7), short(movk(1, 1, 8)), movk(1, 2, 9)]);
    code.extend([short(movn(2, 0, 5)), short(movk(2, 1, 0x7777)), movk(2, 3, 0xffff)]);
    code.extend([
        movz(3, 0, 0xffff),
        add,
        movk(3, 1, 3),
        movz(4, 0, 3),
        movk(3, 0, 4),
        adr,
        movk(5, 2, 6),
    ]);
    code.extend([
        movk(6, 1, 6),
        short(movk(7, 0, 7)),
        movz(8, 0, 1),
        movz(31, 0, 5),
        movk(31, 0, 5),
        movk(8, 0, 2),
    ]);
    // b.ne to the start, and brk #0
    code.extend([
        count,
        0x5400_0001 | (-(code.len() as i32 + 1) as u32 & 0x7_ffff) << 5,
        0xd420_0000,
    ]);
    let space = space_with(&code);
    let run = |cpu: &mut dyn Cpu| {
        let mut t = at(CODE);
        (t.x[6], t.x[7], t.x[9]) = (u64::MAX, u64::MAX, 3);
        (cpu.run(&mut t, 1000), t.pc, t.x)
    };
    let expected = run(&mut Interpreter::new(space.clone(), Arc::new(Still)));
    assert_eq!(expected.0, Exit::Breakpoint(0));
    assert_eq!(expected.2[0], 0x9abc_0000_5678_0001);
    assert_eq!(run(&mut *jit().core(&space, Arc::new(Still))), expected);
}

/// Accesses with vector registers do not leave generated code.
#[test]
fn vector_accesses_are_translated() {
    // ldr q0, [x0]; ldp q1, q2, [x0]; ldr s3, [x0, #4]; ldr d4, [x0], #8; ldur q5, [x0, #-8]; str q0, [x0, x1];
    // ld1 {v6.4s}, [x0]; stp d1, d2, [x0]; brk #0
    let code = [
        0x3dc0_0000,
        0xad40_0801,
        0xbd40_0403,
        0xfc40_8404,
        0x3cdf_8005,
        0x3ca1_6800,
        0x4c40_7806,
        0x6d00_0801,
        0xd420_0000,
    ];
    let (space, code_addr, data_addr) = space_with_16k(&code);
    let jit = jit();
    let mut t = at(code_addr);
    (t.x[0], t.x[1]) = (data_addr, 64);
    assert_eq!(jit.core(&space, Arc::new(Still)).run(&mut t, 100), Exit::Breakpoint(0));
    assert_eq!(jit.counts().interpreted(), []);
}

/// The flags are overwritten behind the jump, but not before a load that faults.
#[test]
fn a_fault_behind_a_jump_shows_the_flags() {
    // cmp x1, #1; b.eq end; ldr x2, [x0]; cmp x1, #0; brk #0; end: brk #1. And: cmp x1, #1; b 0x1100, with the same there.
    let straight = [0xf100_043f, 0x5400_0080, 0xf940_0002, 0xf100_003f, 0xd420_0000, 0xd420_0020];
    let far = [0xf100_043f, 0x5400_07e1, 0xd420_0020];
    let behind = [0xf940_0002, 0xf100_003f, 0xd420_0000];
    for code in [&straight[..], &far] {
        let space = space_with(code);
        write(&space, 0x100, &behind);
        let (mut one, mut other) =
            (Interpreter::new(space.clone(), Arc::new(Still)), jit().core(&space, Arc::new(Still)));
        let (mut expected, mut t) = (at(CODE), at(CODE));
        (expected.x[0], t.x[0]) = (0x7000, 0x7000);
        let exit = one.run(&mut expected, 100);
        assert!(matches!(exit, Exit::MemoryFault(_)));
        assert_eq!(other.run(&mut t, 100), exit);
        assert_eq!((t.pc, t.nzcv), (expected.pc, expected.nzcv));
    }
}

/// A loop that only ends when the function in it has changed, and that has nearly no end of instructions to do.
#[test]
fn a_loop_sees_that_its_code_has_changed() {
    // bl 0x1100; cmp x2, #1; b.ne loop; brk #0, and the function: movz x2, #0; ret
    let space = space_with(&[0x9400_0040, 0xf100_045f, 0x54ff_ffc1, 0xd420_0000]);
    write(&space, 0x100, &[0xd280_0002, 0xd65f_03c0]);
    let jit = jit();
    let (mut one, mut other) =
        (jit.core(&space, Arc::new(Still)), jit.core(&space, Arc::new(Still)));
    std::thread::scope(|scope| {
        let end = scope.spawn(move || one.run(&mut at(CODE), 1 << 50));
        while jit.counts().blocks() == 0 {
            std::thread::yield_now();
        }
        write(&space, 0x100, &[0xd280_0022]);
        other.invalidate(VAddr(CODE + 0x100), 4);
        assert_eq!(end.join().unwrap(), Exit::Breakpoint(0));
    });
}

#[test]
fn unmapped_code_and_changed_permissions_are_seen() {
    let space = space_with(&[0x9100_0400, 0xd420_0000]);
    let mut cpu = jit().core(&space, Arc::new(Still));
    let mut run = || cpu.run(&mut at(CODE), 9);
    assert_eq!(run(), Exit::Breakpoint(0));
    space.protect(VAddr(CODE), 0x1000, Permission::RW).unwrap();
    assert!(matches!(run(), Exit::MemoryFault(_)));
    space.protect(VAddr(CODE), 0x1000, Permission::RX).unwrap();
    assert_eq!(run(), Exit::Breakpoint(0));
    space.unmap(VAddr(CODE), 0x1000).unwrap();
    assert!(matches!(run(), Exit::MemoryFault(_)));
    // Other code at the same address.
    write(&space, 0x1000, &[0xd420_0040]);
    space.map(VAddr(CODE), PAddr(0x1000), 0x1000, Permission::RX).unwrap();
    assert_eq!(run(), Exit::Breakpoint(2));
}

/// Four cores go through pages of code, with room for only a part of what is made of it.
#[test]
fn full_memory_starts_again() {
    // ARM64-on-ARM64 passthrough and `fast_fp` x86-64 code are much denser than guarded FP code,
    // so use enough instructions to fill and reset the 128 KiB test code cache.
    #[cfg(target_arch = "x86_64")]
    let (pairs, rounds, map_bytes) = (8_000_usize, 10_u64, 0x1_0000_u64);
    #[cfg(target_arch = "aarch64")]
    let (pairs, rounds, map_bytes) = (24_000_usize, 4_u64, 0x3_0000_u64);
    // add x0, x0, #1; fadd d0, d0, d1 all along; at the end sub x1, x1, #1; cbnz x1, start; brk #0
    let mut code: Vec<u32> = [0x9100_0400, 0x1e61_2800].repeat(pairs);
    let back = (-((2 * pairs + 1) as i32) as u32 & 0x7_ffff) << 5;
    code.extend([0xd100_0421, 0xb500_0001 | back, 0xd420_0000]);
    let space = AddressSpace::new(PhysicalMemory::new(map_bytes), 39);
    space.map(VAddr(CODE), PAddr(0), map_bytes, Permission::RX).unwrap();
    write(&space, 0, &code);
    let options = Options { code_size: 0x2_0000, ..Default::default() };
    let jit = Jit::new(options).expect("as above");
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let mut cpu = jit.core(&space, Arc::new(Still));
            scope.spawn(move || {
                let mut t = at(CODE);
                t.x[1] = rounds;
                assert_eq!(cpu.run(&mut t, u64::MAX), Exit::Breakpoint(0));
                assert_eq!(t.x[0], rounds * pairs as u64);
            });
        }
    });
    #[cfg(target_arch = "x86_64")]
    assert!(jit.counts().blocks() > 200, "it never got full: {}", jit.counts().blocks());
    #[cfg(target_arch = "aarch64")]
    assert!(jit.counts().blocks() > 900, "it never got full: {}", jit.counts().blocks());
}

/// Arithmetic with all pairs of numbers that are special, with and without small numbers as zero. An infinite result of
/// operands that are not is for generated code.
#[test]
fn infinite_results_are_as_in_the_interpreter() {
    // FMUL, FDIV, FADD, FSUB, FMADD, FCMP and FCMP with zero of numbers, and FMUL, FDIV, FADD, FMLA, FMUL by element, FCMGE and
    // FACGT of vectors.
    let words = [
        0x1e22_0820,
        0x1e22_1820,
        0x1e22_2820,
        0x1e22_3820,
        0x1f02_0c20,
        0x1e22_2020,
        0x1e20_2028,
        0x6e22_dc20,
        0x6e22_fc20,
        0x4e22_d420,
        0x4e22_cc20,
        0x4f82_9020,
        0x6e22_e420,
        0x6ea2_ec20,
    ];
    let special = [
        0_u32,
        1,
        0x7f_ffff,
        0x80_0000,
        0x80_0001,
        0x3f80_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0x7fc0_0000,
        0x7f80_0001,
    ];
    let numbers: Vec<u32> = special.iter().flat_map(|&n| [n, n | 1 << 31]).collect();
    let jit = jit();
    for double in [0, 1 << 22] {
        for word in words.map(|word| word | double) {
            let space = space_with(&[word, 0xd420_0000]);
            let mut interpreter = Interpreter::new(space.clone(), Arc::new(Still));
            let mut core = jit.core(&space, Arc::new(Still));
            for (a, b) in numbers.iter().flat_map(|&a| numbers.iter().map(move |&b| (a, b))) {
                let wide = |n: u32| {
                    // The same kind of number: the exponent 0 or 1 or the largest, with the lowest bit.
                    let exponent = match n >> 23 & 0xff {
                        255 => 0x7ff,
                        254 => 0x7fe,
                        127 => 0x3ff,
                        small => u64::from(small),
                    };
                    let rest = u64::from(n & 0x7f_ffff) << 29 | u64::from(n & 1);
                    u128::from(u64::from(n >> 31) << 63 | exponent << 52 | rest)
                };
                // Ones in the other lanes.
                let of = |n: u32| {
                    if double == 0 {
                        u128::from(n) | 0x3f80_0000_3f80_0000_3f80_0000 << 32
                    } else {
                        wide(n) | 0x3ff << 116
                    }
                };
                for fpcr in [0, 1 << 24] {
                    let run = |cpu: &mut dyn Cpu| {
                        let mut t = at(CODE);
                        (t.v[0], t.v[1], t.v[2], t.v[3]) = (of(b), of(a), of(b), of(a));
                        t.fpcr = fpcr;
                        let exit = cpu.run(&mut t, 10);
                        let fpsr = t.fpsr;
                        ((exit, t.nzcv), t.v, fpsr)
                    };
                    let (exit, v, fpsr) = run(&mut interpreter);
                    let (other_exit, other_v, other_fpsr) = run(&mut *core);
                    let what = format!("{word:08x} of {a:x} and {b:x} with {fpcr:x}");
                    assert_eq!((other_exit, other_v), (exit, v), "{what}");
                    let unsure = nx2_jit::unsure_flags(fpcr, fpsr);
                    assert_eq!((fpsr ^ other_fpsr) & !unsure, 0, "{what}: {fpsr:x} {other_fpsr:x}");
                }
            }
        }
    }
    let left = jit.counts().interpreted();
    // A large number by a very small one, and one by zero, alone and in four lanes.
    for (word, lanes) in [(0x1e22_1820, 1), (0x6e22_fc20, 0x1_0000_0001_0000_0001_0000_0001)] {
        let mut core = jit.core(&space_with(&[word, 0xd420_0000]), Arc::new(Still));
        for (a, b) in [(0x7f00_0000, 0x0080_0001), (0x3f80_0000, 0)] {
            let mut t = at(CODE);
            (t.v[1], t.v[2], t.fpcr) = (a * lanes, b * lanes, 1 << 24);
            assert_eq!((core.run(&mut t, 10), t.v[0]), (Exit::Breakpoint(0), 0x7f80_0000 * lanes));
        }
    }
    assert_eq!(jit.counts().interpreted(), left, "the interpreter was called");
}

/// Small operands that are to be zero are flushed directly in hardware (MXCSR DAZ/FTZ) with zero faults and zero
/// interpreter fallbacks.
#[test]
fn the_host_stops_only_a_few_times_at_small_operands() {
    for word in [0x1e22_0820, 0x1e22_2020, 0x1e38_0020] {
        let space = space_with(&[word, 0xd420_0000]);
        let run = |cpu: &mut dyn Cpu| {
            let mut t = at(CODE);
            (t.v[1], t.v[2], t.fpcr) = (0x0000_1234, 0x4000_0000, 1 << 24);
            ((cpu.run(&mut t, 10), t.x, t.v, t.nzcv), t.fpsr)
        };
        let (expected, expected_fpsr) = run(&mut Interpreter::new(space.clone(), Arc::new(Still)));
        let jit = with(100, false);
        let mut core = jit.core(&space, Arc::new(Still));
        let unsure = nx2_jit::unsure_flags(1 << 24, expected_fpsr);
        for _ in 0..50 {
            let (found, found_fpsr) = run(&mut *core);
            assert_eq!(found, expected, "{word:08x}");
            assert_eq!((found_fpsr ^ expected_fpsr) & !unsure, 0, "{word:08x}");
        }
        assert_eq!(jit.counts().faults(), 0, "{word:08x}");
        assert!(jit.counts().interpreted().is_empty(), "{word:08x}");
        assert_eq!(jit.counts().blocks(), 1, "{word:08x}");
    }
}

/// A loop with a jump that is taken in all rounds but every eighth, one that is never taken, and one back to the start.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_block_is_made_again_along_the_usual_way() {
    let code = [
        0x9240_0803, // and x3, x0, #7
        0xb500_0063, // cbnz x3, +3
        0x9100_0484, // add x4, x4, #1
        0xb400_0060, // cbz x0, +3: to the BRK
        0x9100_04a5, // add x5, x5, #1
        0xd100_0400, // sub x0, x0, #1
        0xb5ff_ff40, // cbnz x0, the start
        0xd420_0000,
    ];
    let run = |cpu: &mut dyn Cpu| {
        let mut t = at(CODE);
        t.x[0] = 10_000;
        (cpu.run(&mut t, u64::MAX), t.x, t.pc)
    };
    let space = space_with(&code);
    let expected = run(&mut Interpreter::new(space.clone(), Arc::new(Still)));
    assert_eq!(expected.0, Exit::Breakpoint(0));
    let made = [0, 100].map(|often| {
        [false, true].map(|check| {
            let jit = with(often, check);
            let mut core = jit.core(&space, Arc::new(Still));
            assert_eq!(run(&mut *core), expected, "{often} {check}");
            let blocks = jit.counts().blocks();
            // Nothing is made again and again.
            (0..3).for_each(|_| assert_eq!(run(&mut *core), expected, "{often} {check}"));
            assert!(jit.counts().blocks() <= blocks + 2, "{often} {check}");
            blocks
        })
    });
    assert!(made[1][0] > made[0][0] && made[1][1] > made[0][1], "{made:?}");
}

#[test]
fn the_checking_mode_finds_no_difference() {
    let space =
        space_with(&[0x9100_0400, 0xf900_0041, 0xf940_0043, 0xd100_0421, 0xb5ff_ff81, 0xd420_0000]);
    let jit = with(1, true);
    let mut t = at(CODE);
    (t.x[1], t.x[2]) = (50, DATA);
    assert_eq!(jit.core(&space, Arc::new(Still)).run(&mut t, 1000), Exit::Breakpoint(0));
    assert_eq!((t.x[0], t.x[3], jit.counts().checked()), (50, 1, 51));
}

/// `fdiv s0, s1, s1; add x0, x0, #1; brk #0`, for zero by zero: generated code leaves the NaN to the interpreter.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_checking_mode_knows_what_is_left_to_the_interpreter() {
    let space = space_with(&[0x1e21_1820, 0x9100_0400, 0xd420_0000]);
    let jit = with(1, true);
    let mut t = at(CODE);
    assert_eq!(jit.core(&space, Arc::new(Still)).run(&mut t, 10), Exit::Breakpoint(0));
    assert_eq!((t.x[0], t.v[0], t.fpsr), (1, 0x7fc0_0000, 1));
    assert_eq!(jit.counts().interpreted(), [(Op::FdivScalar, 1)]);
    assert_eq!((jit.counts().faults(), jit.counts().checked()), (0, 1));
}

/// ARMv8.4-A FEAT_LSE2: unaligned STLR, LDAR, LDAPR, CAS, LDADD, and SWP execute without faulting
/// and match the interpreter in both fast and checking modes.
#[test]
fn unaligned_lse2_atomics_and_ordered_accesses_match_interpreter() {
    let code = [
        0xc89f_fc22, // stlr x2, [x1]
        0xc8df_fc20, // ldar x0, [x1]
        0xf8bf_c023, // ldapr x3, [x1]
        0xc8e0_fc24, // casal x0, x4, [x1]
        0xf8e5_0026, // ldaddal x5, x6, [x1]
        0xf8e7_8028, // swpal x7, x8, [x1]
        0xd420_0000, // brk #0
    ];
    for offset in [0x5f1_u64, 0x5fc, 0xffd] {
        for check in [false, true] {
            let space = AddressSpace::new(PhysicalMemory::new(0x3000), 39);
            space.map(VAddr(CODE), PAddr(0), 0x1000, Permission::RX).unwrap();
            space.map(VAddr(DATA), PAddr(0x1000), 0x2000, Permission::RW).unwrap();
            write(&space, 0, &code);
            let jit = with(1, check);
            let mut t = at(CODE);
            t.x[1] = DATA + offset;
            t.x[2] = 0x1122_3344_5566_7788;
            t.x[4] = 0x1000;
            t.x[5] = 0x234;
            t.x[7] = 0x99aa_bbcc_ddee_ff00;
            assert_eq!(jit.core(&space, Arc::new(Still)).run(&mut t, 100), Exit::Breakpoint(0));
            assert_eq!(t.x[0], 0x1122_3344_5566_7788);
            assert_eq!(t.x[3], 0x1122_3344_5566_7788);
            assert_eq!(t.x[6], 0x1000);
            assert_eq!(t.x[8], 0x1234);
            assert_eq!(space.read::<u64>(VAddr(DATA + offset)), Ok(0x99aa_bbcc_ddee_ff00));
        }
    }
}

/// FRSQRTE, FRSQRTS, FRECPE, and FRECPS match the interpreter across normal, zero, Inf, NaN, and
/// FPCR.FZ=1 inputs, and execute normal + (x, y, z, 0.0) vectors with zero interpreter fallbacks.
#[test]
fn frsqrte_frsqrts_frecpe_frecps_match_interpreter_without_fallbacks() {
    let words = [
        0x7ea1_d820_u32, // frsqrte s0, s1
        0x6ea1_d820,     // frsqrte v0.4s, v1.4s
        0x2ea1_d820,     // frsqrte v0.2s, v1.2s
        0x7ee1_d820,     // frsqrte d0, d1
        0x6ee1_d820,     // frsqrte v0.2d, v1.2d
        0x5ea1_d820,     // frecpe s0, s1
        0x4ea1_d820,     // frecpe v0.4s, v1.4s
        0x5ee1_d820,     // frecpe d0, d1
        0x5ea2_fc20,     // frsqrts s0, s1, s2
        0x4ea2_fc20,     // frsqrts v0.4s, v1.4s, v2.4s
        0x0ea2_fc20,     // frsqrts v0.2s, v1.2s, v2.2s
        0x5ee2_fc20,     // frsqrts d0, d1, d2
        0x4ee2_fc20,     // frsqrts v0.2d, v1.2d, v2.2d
        0x5e22_fc20,     // frecps s0, s1, s2
        0x4e22_fc20,     // frecps v0.4s, v1.4s, v2.4s
        0x5e62_fc20,     // frecps d0, d1, d2
    ];
    let vec_f32 = |a: f32, b: f32, c: f32, d: f32| {
        u128::from(a.to_bits())
            | u128::from(b.to_bits()) << 32
            | u128::from(c.to_bits()) << 64
            | u128::from(d.to_bits()) << 96
    };
    let vec_f64 = |a: f64, b: f64| u128::from(a.to_bits()) | u128::from(b.to_bits()) << 64;
    // Fast-path check: (x, y, z, 0.0) Newton-Raphson sequence runs with zero interpreter fallbacks.
    {
        let code = [
            0x6ea1_d823_u32, // frsqrte v3.4s, v1.4s
            0x6e23_dc64,     // fmul v4.4s, v3.4s, v3.4s
            0x4ea4_fc24,     // frsqrts v4.4s, v1.4s, v4.4s
            0x6e24_dc60,     // fmul v0.4s, v3.4s, v4.4s
            0xd420_0000,     // brk #0
        ];
        let space = space_with(&code);
        let jit = jit();
        let mut t = at(CODE);
        t.v[1] = vec_f32(4.0, 9.0, 16.0, 0.0);
        t.fpcr = 1 << 24;
        let mut expected = t.clone();
        assert_eq!(
            Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 20),
            Exit::Breakpoint(0)
        );
        assert_eq!(jit.core(&space, Arc::new(Still)).run(&mut t, 20), Exit::Breakpoint(0));
        assert_eq!(t.v[0], expected.v[0]);
        assert!(jit.counts().interpreted().is_empty(), "{:?}", jit.counts().interpreted());
        assert_eq!(jit.counts().faults(), 0);
    }
    // Exhaustive edge-case comparison across all 16 forms and both FPCR.FZ modes.
    let pairs = [
        (vec_f32(2.0, 0.5, 100.0, 0.0), vec_f32(0.5, 2.0, 0.01, f32::INFINITY)),
        (vec_f32(0.0, -0.0, f32::INFINITY, -1.0), vec_f32(f32::INFINITY, 1.0, 0.0, 2.0)),
        (
            u128::from(0x0000_0001_u32) | u128::from(0x0080_0000_u32) << 32,
            vec_f32(f32::INFINITY, 4.0, 1.0, 1.0),
        ),
        (vec_f64(4.0, 0.25), vec_f64(0.5, 4.0)),
        (vec_f64(0.0, f64::INFINITY), vec_f64(f64::INFINITY, 0.0)),
    ];
    for word in words {
        let space = space_with(&[word, 0xd420_0000]);
        let jit = jit();
        let mut interp = Interpreter::new(space.clone(), Arc::new(Still));
        let mut core = jit.core(&space, Arc::new(Still));
        for &(v1, v2) in &pairs {
            for fpcr in [0, 1 << 24] {
                let mut t = at(CODE);
                (t.v[1], t.v[2], t.fpcr) = (v1, v2, fpcr);
                let mut expected = t.clone();
                assert_eq!(interp.run(&mut expected, 10), Exit::Breakpoint(0));
                assert_eq!(core.run(&mut t, 10), Exit::Breakpoint(0));
                assert_eq!(t.v[0], expected.v[0], "{word:08x} fpcr={fpcr:x}");
                let unsure = nx2_jit::unsure_flags(fpcr, expected.fpsr);
                assert_eq!((t.fpsr ^ expected.fpsr) & !unsure, 0, "{word:08x} fpcr={fpcr:x}");
            }
        }
    }
}

/// Half-precision FP16 ops and vector fast-NaN paths match the interpreter with zero fallbacks.
#[test]
fn half_precision_fp_and_fast_nan_match_interpreter() {
    // fadd v0.4h, v1.4h, v2.4h; fmul v3.8h, v1.8h, v2.8h; fcmp h1, h2; brk #0
    let code = [0x0e42_1420_u32, 0x6e42_1c23, 0x1ee2_2020, 0xd420_0000];
    let space = space_with(&code);
    let j = jit();
    let mut t = at(CODE);
    // 1.0_f16 = 0x3c00, 2.0_f16 = 0x4000, 3.0_f16 = 0x4200, -1.5_f16 = 0xbe00
    t.v[1] = 0x3c00_4000_4200_be00_3c00_4000_4200_be00;
    t.v[2] = 0x4000_3c00_3c00_4000_4000_3c00_3c00_4000;
    let mut expected = t.clone();
    assert_eq!(
        Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 20),
        Exit::Breakpoint(0)
    );
    assert_eq!(j.core(&space, Arc::new(Still)).run(&mut t, 20), Exit::Breakpoint(0));
    assert_eq!((t.v[0], t.v[3], t.nzcv), (expected.v[0], expected.v[3], expected.nzcv));
    assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());

    // Vector FMUL with a quiet NaN in lane 3 runs via cold fast_nan with zero interpreter calls.
    let nan_code = [0x6e22_dc20_u32, 0xd420_0000];
    let space = space_with(&nan_code);
    for fpcr in [0, 1 << 25] {
        let j = jit();
        let mut t = at(CODE);
        t.v[1] = u128::from(2.0_f32.to_bits())
            | u128::from(3.0_f32.to_bits()) << 32
            | u128::from(4.0_f32.to_bits()) << 64
            | u128::from(0x7fc0_1234_u32) << 96;
        t.v[2] = u128::from(5.0_f32.to_bits())
            | u128::from(6.0_f32.to_bits()) << 32
            | u128::from(7.0_f32.to_bits()) << 64
            | u128::from(1.0_f32.to_bits()) << 96;
        t.fpcr = fpcr;
        let mut expected = t.clone();
        assert_eq!(
            Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 10),
            Exit::Breakpoint(0)
        );
        assert_eq!(j.core(&space, Arc::new(Still)).run(&mut t, 10), Exit::Breakpoint(0));
        assert_eq!((t.v[0], t.fpsr), (expected.v[0], expected.fpsr));
        assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());
    }
}

/// ADC/SBC, LDR literal (GPR and SIMD), CLREX, and intra-granule unaligned LSE atomics run
/// without interpreter fallbacks and match the interpreter.
#[test]
fn adc_sbc_ldr_lit_clrex_and_atomic_minmax_match_interpreter() {
    let code = [
        0x9a02_0023_u32, // adc x3, x1, x2
        0xba02_0024,     // adcs x4, x1, x2
        0xda02_0025,     // sbc x5, x1, x2
        0xfa02_0026,     // sbcs x6, x1, x2
        0x5800_00a7,     // ldr x7, +20 (literal at CODE + 36)
        0x5c00_0088,     // ldr d8, +16 (literal at CODE + 36)
        0xd503_3f5f,     // clrex
        0xf8e9_400a,     // ldsmaxal x9, x10, [x0]
        0xd420_0000,     // brk #0
        0x1122_3344,     // literal low
        0x5566_7788,     // literal high
    ];
    let (space, code_addr, data_addr) = space_with_16k(&code);
    space.memory().write(PAddr(0x4004), 100_u64);
    let jit = jit();
    let mut t = at(code_addr);
    (t.x[0], t.x[1], t.x[2], t.x[9], t.nzcv) = (data_addr + 4, 10, 3, 250, 1 << 29);
    let mut expected = t.clone();
    assert_eq!(
        Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 50),
        Exit::Breakpoint(0)
    );
    space.memory().write(PAddr(0x4004), 100_u64);
    assert_eq!(jit.core(&space, Arc::new(Still)).run(&mut t, 50), Exit::Breakpoint(0));
    assert_eq!((t.x, t.v[8], t.nzcv), (expected.x, expected.v[8], expected.nzcv));
    assert_eq!(space.memory().read::<u64>(PAddr(0x4004)), 250);
    #[cfg(target_arch = "x86_64")]
    assert!(jit.counts().interpreted().is_empty(), "{:?}", jit.counts().interpreted());
    #[cfg(target_arch = "aarch64")]
    assert!(
        jit.counts().interpreted().iter().all(|(op, _)| *op == Op::AtomicOp),
        "{:?}",
        jit.counts().interpreted()
    );
}

/// FP16 FMUL by element, FP16/QNaN FMAX/FMIN/FMAXNM/FMINNM, and SCVTF/UCVTF/FCVTZ fixed-point
/// match the interpreter with zero interpreter fallbacks.
#[test]
fn fp16_element_mul_extreme_and_fixed_point_match_interpreter_without_fallbacks() {
    // 1. FP16 FMUL by element (4H, 8H with m >= 16, scalar H) + FP16 FMAX/FMIN/FMAXNM/FMINNM.
    let code = [
        0x0f02_9020_u32, // fmul v0.4h, v1.4h, v2.h[0]
        0x4f12_9823,     // fmul v3.8h, v1.8h, v2.h[5] (m = 18 -> V2, index = 5)
        0x5f02_9024,     // fmul h4, h1, v2.h[0]
        0x4e42_3425,     // fmax v5.8h, v1.8h, v2.8h
        0x4ec2_3426,     // fmin v6.8h, v1.8h, v2.8h
        0x4e42_0427,     // fmaxnm v7.8h, v1.8h, v2.8h
        0x4ec2_0428,     // fminnm v8.8h, v1.8h, v2.8h
        0x1ee2_4829,     // fmax h9, h1, h2
        0x1ee2_582a,     // fmin h10, h1, h2
        0xd420_0000,     // brk #0
    ];
    let space = space_with(&code);
    let j = jit();
    let mut t = at(CODE);
    t.v[1] = 0x3c00_4000_4200_be00_3c00_4000_4200_be00;
    t.v[2] = 0x4000_3c00_4400_c000_4000_3c00_4400_c000;
    let mut expected = t.clone();
    assert_eq!(
        Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 50),
        Exit::Breakpoint(0)
    );
    assert_eq!(j.core(&space, Arc::new(Still)).run(&mut t, 50), Exit::Breakpoint(0));
    assert_eq!((t.v, t.fpsr), (expected.v, expected.fpsr));
    assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());

    // 2. Single-precision FMUL by element + FMAX/FMIN/FMAXNM/FMINNM with QNaN in lane 3.
    let nan_code = [
        0x4f82_9020_u32, // fmul v0.4s, v1.4s, v2.s[0]
        0x4e22_f423,     // fmax v3.4s, v1.4s, v2.4s
        0x4ea2_f424,     // fmin v4.4s, v1.4s, v2.4s
        0x4e22_c425,     // fmaxnm v5.4s, v1.4s, v2.4s
        0x4ea2_c426,     // fminnm v6.4s, v1.4s, v2.4s
        0xd420_0000,     // brk #0
    ];
    let space = space_with(&nan_code);
    for fpcr in [0, 1 << 24, 1 << 25, (1 << 24) | (1 << 25)] {
        let j = jit();
        let mut t = at(CODE);
        t.v[1] = u128::from(2.0_f32.to_bits())
            | u128::from((-3.0_f32).to_bits()) << 32
            | u128::from(0.0_f32.to_bits()) << 64
            | u128::from(0x7fc0_1234_u32) << 96;
        t.v[2] = u128::from(5.0_f32.to_bits())
            | u128::from(1.0_f32.to_bits()) << 32
            | u128::from((-0.0_f32).to_bits()) << 64
            | u128::from(4.0_f32.to_bits()) << 96;
        t.fpcr = fpcr;
        let mut expected = t.clone();
        assert_eq!(
            Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 50),
            Exit::Breakpoint(0)
        );
        assert_eq!(j.core(&space, Arc::new(Still)).run(&mut t, 50), Exit::Breakpoint(0));
        assert_eq!(t.v, expected.v, "fpcr={fpcr:x}");
        let unsure = nx2_jit::unsure_flags(fpcr, expected.fpsr);
        assert_eq!((t.fpsr ^ expected.fpsr) & !unsure, 0, "fpcr={fpcr:x}");
        assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());
    }

    // 3. Fixed-point SCVTF/UCVTF (scalar 32/64 -> S/D/H, vector 4S/2D) and FCVTZS/FCVTZU.
    let fixed_code = [
        0x1e02_c020_u32, // scvtf s0, w1, #16
        0x1e03_c041,     // ucvtf s1, w2, #16
        0x9e42_a062,     // scvtf d2, x3, #24
        0x9e43_8083,     // ucvtf d3, x4, #32 (with x4 >= 2^63)
        0x1ec2_e024,     // scvtf h4, w1, #8
        0x4f30_e4a5,     // scvtf v5.4s, v5.4s, #16
        0x6f30_e4c6,     // ucvtf v6.4s, v6.4s, #16
        0x1e18_c005,     // fcvtzs w5, s0, #16
        0x9e59_a046,     // fcvtzu x6, d2, #24
        0xd420_0000,     // brk #0
    ];
    let space = space_with(&fixed_code);
    let j = jit();
    let mut t = at(CODE);
    t.x[1] = 0x0003_8000;
    t.x[2] = 0x8000_4000;
    t.x[3] = 0x0000_0012_3456_7800;
    t.x[4] = 0x9000_0000_0000_0001;
    t.v[5] = u128::from(0x0001_8000_u32) | u128::from(0xffff_0000_u32) << 32;
    t.v[6] = u128::from(0x8000_8000_u32) | u128::from(0x0004_0000_u32) << 32;
    let mut expected = t.clone();
    assert_eq!(
        Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 50),
        Exit::Breakpoint(0)
    );
    assert_eq!(j.core(&space, Arc::new(Still)).run(&mut t, 50), Exit::Breakpoint(0));
    assert_eq!((t.x, t.v, t.fpsr), (expected.x, expected.v, expected.fpsr));
    assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());
}

/// Spilled guest GPRs (X16..X18, X24..X30, guest SP), MOVK/BFM read-modify-write, 4-spilled-reg
/// MADD, BLR X30, MRS/MSR TPIDR/NZCV, and stack STP/LDP match the interpreter with zero fallbacks.
#[test]
fn spilled_registers_sp_and_sysregs_match_interpreter_without_fallbacks() {
    let code = [
        0xd100_83ff_u32, // sub sp, sp, #32
        0xa900_7bfd,     // stp x29, x30, [sp]
        0x9100_03fd,     // mov x29, sp
        0xf2a1_235c,     // movk x28, #0x91a, lsl #16
        0xb344_3f9b,     // bfm x27, x28, #4, #15
        0x9b18_6f5a,     // madd x26, x26, x24, x27
        0x8b19_0332,     // add x18, x25, x25
        0xd53b_d040,     // mrs x0, tpidr_el0
        0xd53b_d071,     // mrs x17, tpidrro_el0
        0xd51b_d052,     // msr tpidr_el0, x18
        0xd53b_d050,     // mrs x16, tpidr_el0
        0xd53b_421d,     // mrs x29, nzcv
        0xa940_7bfd,     // ldp x29, x30, [sp]
        0x9100_83ff,     // add sp, sp, #32
        0xd420_0000,     // brk #0
    ];
    let (space, code_addr, data_addr) = space_with_16k(&code);
    for check in [false, true] {
        let j = with(1, check);
        let mut t = at(code_addr);
        t.sp = data_addr + 0x200;
        t.x[18] = 0x1818_1818;
        t.x[24] = 7;
        t.x[25] = 0x1234_5678;
        t.x[26] = 11;
        t.x[27] = 0xffff_0000_aaaa_bbbb;
        t.x[28] = 0x0000_0000_1234_5678;
        t.x[29] = 0xdead_beef;
        t.x[30] = 0xcafe_babe;
        t.nzcv = 0xa000_0000;
        t.tpidr_el0 = 0x1111_2222_3333_4444;
        t.tpidrro_el0 = 0x5555_6666_7777_8888;
        let mut expected = t.clone();
        assert_eq!(
            Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 100),
            Exit::Breakpoint(0)
        );
        assert_eq!(j.core(&space, Arc::new(Still)).run(&mut t, 100), Exit::Breakpoint(0));
        assert_eq!(
            (t.x, t.sp, t.pc, t.nzcv, t.tpidr_el0, t.tpidrro_el0),
            (
                expected.x,
                expected.sp,
                expected.pc,
                expected.nzcv,
                expected.tpidr_el0,
                expected.tpidrro_el0
            )
        );
        #[cfg(target_arch = "aarch64")]
        assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());
    }
}

/// System registers CTR_EL0, DCZID_EL0, CNTFRQ_EL0, CNTPCT_EL0 and CNTVCT_EL0 (including XZR and
/// live flags/GPRs/SIMD across the counter call and STLR) match the interpreter.
#[test]
fn counter_and_id_mrs_and_stlr_preserve_state_and_match_interpreter() {
    use std::sync::atomic::AtomicU64;

    struct SteppingClock(AtomicU64);
    impl nx2_types::Clock for SteppingClock {
        fn ticks(&self) -> u64 {
            self.0.fetch_add(100, Ordering::Relaxed)
        }
        fn unix_seconds(&self) -> i64 {
            0
        }
    }

    let code = [
        0xeb02_0025_u32, // subs x5, x1, x2  (sets flags in host)
        0xd53b_0026,     // mrs x6, ctr_el0
        0xd53b_00e7,     // mrs x7, dczid_el0
        0xd53b_e008,     // mrs x8, cntfrq_el0
        0xd53b_e029,     // mrs x9, cntpct_el0
        0xd53b_e05f,     // mrs xzr, cntvct_el0 (advances clock, discards result)
        0xd53b_e04a,     // mrs x10, cntvct_el0
        0xc89f_fc0b,     // stlr x11, [x0] (preserves live host flags across LOCK ADD)
        0x9a82_b02c,     // csel x12, x1, x2, lt (consumes flags set by subs above)
        0xd420_0000,     // brk #0
    ];
    let (space, code_addr, data_addr) = space_with_16k(&code);
    let mut t = at(code_addr);
    t.x[0] = data_addr;
    t.x[1] = 10;
    t.x[2] = 25;
    t.x[3] = 0x1234_5678_9abc_def0;
    t.x[4] = 0xfedc_ba98_7654_3210;
    t.x[11] = 0xdead_beef_cafe_babe;
    t.v[4] = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10;
    t.v[15] = 0xf1f2_f3f4_f5f6_f7f8_f9fa_fbfc_fdfe_ff00;

    let mut expected = t.clone();
    let interp_clock = Arc::new(SteppingClock(AtomicU64::new(1000)));
    assert_eq!(
        Interpreter::new(space.clone(), interp_clock).run(&mut expected, 100),
        Exit::Breakpoint(0)
    );
    let expected_mem: u64 = space.memory().read(PAddr(0x4000));

    // Reset memory before JIT run.
    space.memory().write(PAddr(0x4000), 0_u64);
    let j = jit();
    let jit_clock = Arc::new(SteppingClock(AtomicU64::new(1000)));
    assert_eq!(j.core(&space, jit_clock).run(&mut t, 100), Exit::Breakpoint(0));
    let jit_mem: u64 = space.memory().read(PAddr(0x4000));

    assert_eq!((t.x, t.v, t.nzcv, jit_mem), (expected.x, expected.v, expected.nzcv, expected_mem));
    assert_eq!(t.x[9], 1000);
    assert_eq!(t.x[10], 1200);
    assert_eq!(t.x[12], 10);
    #[cfg(target_arch = "x86_64")]
    assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());
}

/// Vectorized integer ASIMD instructions (SDOT/UDOT, 8-bit MUL/MLA/ADDP/ADDV, ADDLV, ABDL/ABAL,
/// ADDHN, RBIT, CLS/CLZ, PMUL/PMULL, saturating add/sub/abs/neg/narrow/DSP/shifts, and all-scale
/// variable/rounding/saturating shifts) match the interpreter (including FPSR.QC and NZCV) with
/// zero interpreter fallbacks.
#[test]
fn asimd_integer_sat_dsp_shift_and_poly_match_interpreter_without_fallbacks() {
    let code = [
        // 1. Arithmetic, dot products, reductions, bitwise, and polynomial multiplies.
        0x4e82_9423_u32, // sdot v3.4s, v1.16b, v2.16b
        0x6e82_9424,     // udot v4.4s, v1.16b, v2.16b
        0x4f82_e025,     // sdot v5.4s, v1.16b, v2.4b[0]
        0x6f82_e826,     // udot v6.4s, v1.16b, v2.4b[1]
        0x4e22_9c27,     // mul v7.16b, v1.16b, v2.16b
        0x4e22_9427,     // mla v7.16b, v1.16b, v2.16b
        0x4e22_bc28,     // addp v8.16b, v1.16b, v2.16b
        0x4e31_b829,     // addv b9, v1.16b
        0x4e30_382a,     // saddlv h10, v1.16b
        0x6e70_382b,     // uaddlv s11, v1.8h
        0x6eb0_382c,     // uaddlv d12, v1.4s
        0x0e22_702d,     // sabdl v13.8h, v1.8b, v2.8b
        0x2ea2_502d,     // uabal v13.2d, v1.2s, v2.2s
        0x0e62_402e,     // addhn v14.8b, v1.8h, v2.8h
        0x2ea2_602f,     // rsubhn v15.4h, v1.4s, v2.4s
        0x6e60_5830,     // rbit v16.16b, v1.16b
        0x4e60_4831,     // cls v17.8h, v1.8h
        0x6ea0_4832,     // clz v18.4s, v1.4s
        0x6e22_9c33,     // pmul v19.16b, v1.16b, v2.16b
        0x0e22_e034,     // pmull v20.8h, v1.8b, v2.8b
        0x0ee2_e035,     // pmull v21.1q, v1.1d, v2.1d
        // 2. Saturating integer & DSP ops (vector and scalar).
        0x4ee2_0c36, // sqadd v22.2d, v1.2d, v2.2d
        0x6ea2_2c37, // uqsub v23.4s, v1.4s, v2.4s
        0x5ee2_0c38, // sqadd d24, d1, d2
        0x4e60_3839, // suqadd v25.8h, v1.8h
        0x6ea0_383a, // usqadd v26.4s, v1.4s
        0x4e20_783b, // sqabs v27.16b, v1.16b
        0x6ee0_783c, // sqneg v28.2d, v1.2d
        0x0ea1_483d, // sqxtn v29.2s, v1.2d
        0x2ea1_483e, // uqxtn v30.2s, v1.2d
        0x2ea1_283f, // sqxtun v31.2s, v1.2d
        0x4e62_b423, // sqdmulh v3.8h, v1.8h, v2.8h
        0x6ea2_b424, // sqrdmulh v4.4s, v1.4s, v2.4s
        0x6e62_8425, // sqrdmlah v5.8h, v1.8h, v2.8h
        0x6ea2_8c26, // sqrdmlsh v6.4s, v1.4s, v2.4s
        0x0e62_d027, // sqdmull v7.4s, v1.4h, v2.4h
        0x0ea2_9028, // sqdmlal v8.2d, v1.2s, v2.2s
        0x5ea2_b029, // sqdmlsl d9, s1, s2
        // 3. Saturating immediate & variable/rounding/saturating lane shifts (preserving NZCV on non-sat).
        0x4f13_742a, // sqshl v10.8h, v1.8h, #3
        0x6f25_642b, // sqshlu v11.4s, v1.4s, #5
        0x0f1c_9c2c, // sqrshrn v12.8b, v1.8h, #4
        0x2f28_8c2d, // sqrshrun v13.4h, v1.4s, #8
        0xeb02_0020, // subs x0, x1, x2 (live flags before Shl/Rshl)
        0x4e22_442e, // sshl v14.16b, v1.16b, v2.16b
        0x4ee2_442f, // sshl v15.2d, v1.2d, v2.2d
        0x6e62_5430, // urshl v16.8h, v1.8h, v2.8h
        0x4ee2_5431, // srshl v17.2d, v1.2d, v2.2d
        0x9a82_b023, // csel x3, x1, x2, lt (consumes flags preserved across Shl/Rshl)
        0x4e22_4c32, // sqshl v18.16b, v1.16b, v2.16b
        0x6ea2_5c33, // uqrshl v19.4s, v1.4s, v2.4s
        0x5ee2_5c34, // sqrshl d20, d1, d2
        0xd420_0000, // brk #0
    ];
    let space = space_with(&code);
    let j = jit();
    let mut t = at(CODE);
    t.x[1] = 10;
    t.x[2] = 25;
    t.v[1] = 0x8000_7fff_8000_0001_ffff_ff80_7f80_01ff;
    t.v[2] = 0x8000_0003_fffe_0005_0002_00fc_03fe_0507;
    t.v[5] = 0x7fff_8000_1234_5678_9abc_def0_0001_ffff;
    t.v[6] = 0x7fff_ffff_8000_0000_0000_0001_ffff_fffe;
    t.v[8] = 0x7fff_ffff_ffff_fff0_8000_0000_0000_0010;
    t.v[9] = 0x8000_0000_0000_0005;
    t.v[13] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    t.v[25] = 0x7fff_8000_0010_ffe0_0001_ffff_7f00_8001;
    t.v[26] = 0xffff_fffe_0000_0005_8000_0000_7fff_ffff;
    let mut expected = t.clone();
    assert_eq!(
        Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 200),
        Exit::Breakpoint(0)
    );
    assert_eq!(j.core(&space, Arc::new(Still)).run(&mut t, 200), Exit::Breakpoint(0));
    assert_eq!((t.x, t.v, t.nzcv, t.fpsr), (expected.x, expected.v, expected.nzcv, expected.fpsr));
    assert_ne!(t.fpsr & (1 << 27), 0, "expected FPSR.QC saturation flag");
    assert_eq!(t.x[3], 10);
    #[cfg(target_arch = "x86_64")]
    assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());
}

/// Vectorized FP and FP16 ASIMD paths (FP16 FABS/FNEG/FSQRT/FMLA/FMLS/compares/pairs/reductions/
/// FCVTN/FCCMP/FCVT H<->D/CVTF/FCVT*/FRINT*, FRINTA, FCVTAS, 64-bit CVTF/FCVT*, FCVT fixed-point
/// vector, and FMULX) match the interpreter with zero interpreter fallbacks.
#[test]
fn asimd_fp_and_fp16_remaining_paths_match_interpreter_without_fallbacks() {
    let f16_bits = |v: f32| -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let frac = ((bits >> 13) & 0x03ff) as u16;
        if v == 0.0 { sign } else { sign | ((exp as u16) << 10) | frac }
    };
    let pack_h = |vals: [f32; 8]| -> u128 {
        vals.iter()
            .enumerate()
            .fold(0_u128, |acc, (i, &v)| acc | u128::from(f16_bits(v)) << (16 * i))
    };
    let pack_s = |vals: [f32; 4]| -> u128 {
        vals.iter()
            .enumerate()
            .fold(0_u128, |acc, (i, &v)| acc | u128::from(v.to_bits()) << (32 * i))
    };
    let pack_d =
        |a: f64, b: f64| -> u128 { u128::from(a.to_bits()) | u128::from(b.to_bits()) << 64 };

    let fp16_code = [
        0x4ef8_f823_u32, // fabs v3.8h, v1.8h
        0x6ef8_f824,     // fneg v4.8h, v1.8h
        0x6ef9_f865,     // fsqrt v5.8h, v3.8h
        0x1ee1_c066,     // fsqrt h6, h3
        0x1ee2_8827,     // fnmul h7, h1, h2
        0x1fe2_0c28,     // fmadd h8, h1, h2, h3
        0x4e42_0c29,     // fmla v9.8h, v1.8h, v2.8h
        0x4ec2_0c2a,     // fmls v10.8h, v1.8h, v2.8h
        0x4f02_102b,     // fmla v11.8h, v1.8h, v2.h[0]
        0x4f02_582c,     // fmls v12.8h, v1.8h, v2.h[2]
        0x4e42_242d,     // fcmeq v13.8h, v1.8h, v2.8h
        0x6e42_242e,     // fcmge v14.8h, v1.8h, v2.8h
        0x6ec2_2c2f,     // facgt v15.8h, v1.8h, v2.8h
        0x6ef8_c830,     // fcmge v16.8h, v1.8h, #0.0
        0x6ec2_1431,     // fabd v17.8h, v1.8h, v2.8h
        0x6e42_1432,     // faddp v18.8h, v1.8h, v2.8h
        0x6e42_3433,     // fmaxp v19.8h, v1.8h, v2.8h
        0x5e30_d834,     // faddp h20, v1.2h
        0x5eb0_f835,     // fminp h21, v1.2h
        0x4e30_f836,     // fmaxv h22, v1.8h
        0x4eb0_c837,     // fminnmv h23, v1.8h
        0x0e21_6bf8,     // fcvtn v24.4h, v31.4s
        0x1ee2_0425,     // fccmp h1, h2, #5, eq
        0x1ee2_c020,     // fcvt d0, h1
        0x1e63_c001,     // fcvt h1, d0
        0x4e79_d839,     // scvtf v25.8h, v1.8h
        0x6e79_d83a,     // ucvtf v26.8h, v1.8h
        0x4ef9_b83b,     // fcvtzs v27.8h, v1.8h
        0x4e79_c83c,     // fcvtas v28.8h, v1.8h
        0x6e79_883d,     // frinta v29.8h, v1.8h
        0x1ee6_403e,     // frinta h30, h1
        0x4e42_1c2d,     // fmulx v13.8h, v1.8h, v2.8h
        0xd420_0000,     // brk #0
    ];
    let space = space_with(&fp16_code);
    let j = jit();
    let mut t = at(CODE);
    t.v[1] = pack_h([1.5, -2.25, 3.5, -0.5, 4.0, -7.5, 0.25, 9.0]);
    t.v[2] = pack_h([2.0, 1.5, -1.25, 3.0, -0.5, 2.5, 4.0, -1.0]);
    t.v[9] = pack_h([0.5, 1.0, -1.5, 2.0, 0.25, -0.75, 1.25, -2.5]);
    t.v[10] = pack_h([1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0]);
    t.v[11] = pack_h([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    t.v[12] = pack_h([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]);
    t.v[31] = pack_s([1.25, -3.5, 8.75, 0.5]);
    let mut expected = t.clone();
    assert_eq!(
        Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 200),
        Exit::Breakpoint(0)
    );
    assert_eq!(j.core(&space, Arc::new(Still)).run(&mut t, 200), Exit::Breakpoint(0));
    assert_eq!((t.x, t.v, t.nzcv, t.fpsr), (expected.x, expected.v, expected.nzcv, expected.fpsr));
    #[cfg(target_arch = "x86_64")]
    assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());

    // Single/Double remaining paths: FRINTA, FCVTAS, 64-bit CVTF/FCVT*, FCVT fixed, FMULX.
    let fp32_64_code = [
        0x6e21_8943_u32, // frinta v3.4s, v10.4s
        0x6e61_8964,     // frinta v4.2d, v11.2d
        0x4e21_c945,     // fcvtas v5.4s, v10.4s
        0x4e61_c966,     // fcvtas v6.2d, v11.2d
        0x6e61_b967,     // fcvtzu v7.2d, v11.2d
        0x9e64_0161,     // fcvtas x1, d11
        0x9e65_0162,     // fcvtau x2, d11
        0x6e61_d988,     // ucvtf v8.2d, v12.2d
        0x4f30_fd49,     // fcvtzs v9.4s, v10.4s, #16
        0x6f70_fd6d,     // fcvtzu v13.2d, v11.2d, #16
        0x4e2e_dd4f,     // fmulx v15.4s, v10.4s, v14.4s
        0x6f8e_9150,     // fmulx v16.4s, v10.4s, v14.s[0]
        0xd420_0000,     // brk #0
    ];
    let space = space_with(&fp32_64_code);
    let j = jit();
    let mut t = at(CODE);
    t.v[10] = pack_s([1.5, -2.5, 3.25, -0.75]);
    t.v[11] = pack_d(2.5, 12.75);
    t.v[12] = u128::from(0x9000_0000_0000_0005_u64) | u128::from(0x0000_0000_0000_1234_u64) << 64;
    t.v[14] = pack_s([2.0, -0.5, 4.0, 1.25]);
    let mut expected = t.clone();
    assert_eq!(
        Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 200),
        Exit::Breakpoint(0)
    );
    assert_eq!(j.core(&space, Arc::new(Still)).run(&mut t, 200), Exit::Breakpoint(0));
    assert_eq!((t.x, t.v, t.nzcv, t.fpsr), (expected.x, expected.v, expected.nzcv, expected.fpsr));
    #[cfg(target_arch = "x86_64")]
    assert!(j.counts().interpreted().is_empty(), "{:?}", j.counts().interpreted());
}

#[test]
fn fast_fp_and_wide_loop_pinning() {
    // Self-loop touching 10 GPRs (X0..X9), 14 SIMD registers (V0..V13), YIELD, and FMLA.4S:
    // exercises partial loop pinning (>8 GPRs and >12 XMMs) plus default `fast_fp: true`.
    let code = [
        0x9100_0421, // add x1, x1, #1
        0x9100_0842, // add x2, x2, #2
        0x9100_0c63, // add x3, x3, #3
        0x9100_1084, // add x4, x4, #4
        0x9100_14a5, // add x5, x5, #5
        0x9100_18c6, // add x6, x6, #6
        0x9100_1ce7, // add x7, x7, #7
        0x9100_2108, // add x8, x8, #8
        0x8b02_0029, // add x9, x1, x2
        0x4e21_cc40, // fmla v0.4s, v2.4s, v1.4s
        0x4e23_cc80, // fmla v0.4s, v4.4s, v3.4s
        0x4e25_ccc5, // fmla v5.4s, v6.4s, v5.4s
        0x4e28_cd27, // fmla v7.4s, v9.4s, v8.4s
        0x4e2b_cd8a, // fmla v10.4s, v12.4s, v11.4s
        0x4e22_cdad, // fmla v13.4s, v13.4s, v2.4s
        0xd503_203f, // yield
        0xd100_0400, // sub x0, x0, #1
        0xb5ff_fde0, // cbnz x0, start (-17 * 4)
        0xd420_0000, // brk #0
    ];
    let space = space_with(&code);
    let jit = Jit::new(Options::default()).expect("supported host");
    let mut t = at(CODE);
    t.x[0] = 32;
    for (i, slot) in t.v.iter_mut().enumerate().take(14) {
        let f = (i as f32 + 1.0) * 0.25;
        *slot = u128::from(f.to_bits())
            | u128::from((f + 0.5).to_bits()) << 32
            | u128::from((f + 1.0).to_bits()) << 64
            | u128::from((f + 1.5).to_bits()) << 96;
    }
    let mut expected = t.clone();
    assert_eq!(
        Interpreter::new(space.clone(), Arc::new(Still)).run(&mut expected, 10_000),
        Exit::Breakpoint(0)
    );
    assert_eq!(jit.core(&space, Arc::new(Still)).run(&mut t, 10_000), Exit::Breakpoint(0));
    assert_eq!((t.x, t.v), (expected.x, expected.v));
    #[cfg(target_arch = "x86_64")]
    assert!(jit.counts().interpreted().is_empty(), "{:?}", jit.counts().interpreted());
}
