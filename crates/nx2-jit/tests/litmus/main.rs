//! No order of the threads shows a result that Arm does not allow.

mod programs;

use std::sync::{Arc, Barrier};
use std::time::Duration;

use nx2_cpu::{Cpu, Exit, Interpreter, ThreadContext};
use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
use nx2_types::{Clock, PAddr, VAddr};

struct Still;

impl Clock for Still {
    fn ticks(&self) -> u64 {
        0
    }
    fn unix_seconds(&self) -> i64 {
        0
    }
}

const CODE: u64 = 0x1000;
const X: u64 = 0x2000;
const Y: u64 = 0x2800;

fn check(core: impl Fn(AddressSpace) -> Box<dyn Cpu> + Sync) {
    let space = AddressSpace::new(PhysicalMemory::new(0x2000), 39);
    space.map(VAddr(CODE), PAddr(0), 0x1000, Permission::RX).unwrap();
    space.map(VAddr(X), PAddr(0x1000), 0x1000, Permission::RW).unwrap();
    for litmus in programs::ALL {
        for (n, words) in litmus.threads.iter().enumerate() {
            let at = PAddr(n as u64 * 0x100);
            space
                .memory()
                .copy_in(at, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
            space.memory().write(at.add(words.len() as u64 * 4), 0xd420_0000_u32); // BRK
        }
        let thread = |n: usize| {
            let mut cpu = core(space.clone());
            move || {
                let mut t = ThreadContext { pc: CODE + n as u64 * 0x100, ..Default::default() };
                (t.x[0], t.x[1]) = (X, Y);
                assert_eq!(cpu.run(&mut t, u64::MAX), Exit::Breakpoint(0));
                [t.x[4], t.x[5]]
            }
        };
        let (rounds, shown) = programs::run(
            litmus,
            20_000,
            Duration::from_secs(1),
            thread,
            || [X, Y].map(|at| space.read(VAddr(at)).unwrap()),
            || [X, Y].iter().for_each(|&at| space.write(VAddr(at), 0_u64).unwrap()),
        );
        println!("{shown:6} of {rounds} {}", litmus.name);
        if litmus.name == programs::SAME_VALUE {
            // A known difference: a store exclusive looks at the value, and not at who stored.
            assert_eq!(
                shown, rounds,
                "it is not a difference any more: say so in docs/hw/processor.md"
            );
        } else {
            assert!(litmus.allowed || shown == 0, "{}: {shown} of {rounds}", litmus.name);
        }
    }
}

/// Takes two elements from a list, says that they are its own, and puts them back in the order in which it took them.
// mov x9, #1;
// ldaxr x3, [x0]; cbz x3, #-4; ldr x4, [x3]; nop; nop; nop; nop; nop; nop; nop; nop; stxr w5, x4, [x0]; cbnz w5, #-48;
// ldaxr x6, [x0]; cbz x6, #-4; ldr x4, [x6]; nop; nop; nop; nop; nop; nop; nop; nop; stxr w5, x4, [x0]; cbnz w5, #-48;
// add x10, x3, #8; swpal x9, x11, [x10]; ldadd x11, x12, [x1];
// add x10, x6, #8; swpal x9, x11, [x10]; ldadd x11, x12, [x1];
// add x10, x3, #8; stlr xzr, [x10]; ldxr x4, [x0]; str x4, [x3]; stlxr w5, x3, [x0]; cbnz w5, #-12;
// add x10, x6, #8; stlr xzr, [x10]; ldxr x4, [x0]; str x4, [x6]; stlxr w5, x6, [x0]; cbnz w5, #-12;
// subs x2, x2, #1; b.ne #-180; brk #0
const LIST: &[u32] = &[
    0xd2800029, 0xc85ffc03, 0xb4ffffe3, 0xf9400064, 0xd503201f, 0xd503201f, 0xd503201f, 0xd503201f,
    0xd503201f, 0xd503201f, 0xd503201f, 0xd503201f, 0xc8057c04, 0x35fffe85, 0xc85ffc06, 0xb4ffffe6,
    0xf94000c4, 0xd503201f, 0xd503201f, 0xd503201f, 0xd503201f, 0xd503201f, 0xd503201f, 0xd503201f,
    0xd503201f, 0xc8057c04, 0x35fffe85, 0x9100206a, 0xf8e9814b, 0xf82b002c, 0x910020ca, 0xf8e9814b,
    0xf82b002c, 0x9100206a, 0xc89ffd5f, 0xc85f7c04, 0xf9000064, 0xc805fc03, 0x35ffffa5, 0x910020ca,
    0xc89ffd5f, 0xc85f7c04, 0xf90000c4, 0xc805fc06, 0x35ffffa5, 0xf1000442, 0x54fffa61, 0xd4200000,
];

/// The elements of a list without locks are never in two threads at once, and all are there at the end.
///
/// X0 is the address of the head, X1 of a count of elements that somebody else had, X2 the rounds. An element is the
/// address of the next one, and then a 1 while a thread has it. Between reading an element and taking it the program waits
/// a little, so that others often take it, take the next, and put the first back meanwhile.
fn check_list(core: impl Fn(AddressSpace) -> Box<dyn Cpu> + Sync) {
    const ELEMENTS: u64 = 6;
    const HEAD: u64 = X;
    const WRONG: u64 = X + 0x40;
    const THREADS: usize = 4;
    const ROUNDS: u64 = 100_000;
    let element = |n: u64| X + 0x100 + n * 0x40;
    let space = AddressSpace::new(PhysicalMemory::new(0x2000), 39);
    space.map(VAddr(CODE), PAddr(0), 0x1000, Permission::RX).unwrap();
    space.map(VAddr(X), PAddr(0x1000), 0x1000, Permission::RW).unwrap();
    space
        .memory()
        .copy_in(PAddr(0), &LIST.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
    space.write(VAddr(HEAD), element(0)).unwrap();
    for n in 0..ELEMENTS - 1 {
        space.write(VAddr(element(n)), element(n + 1)).unwrap();
    }
    let start = Barrier::new(THREADS);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                let mut cpu = core(space.clone());
                let mut t = ThreadContext { pc: CODE, ..Default::default() };
                t.x[..3].copy_from_slice(&[HEAD, WRONG, ROUNDS]);
                start.wait();
                // A list that is broken can be empty for ever.
                let exit = cpu.run(&mut t, 2000 * ROUNDS);
                assert_eq!(exit, Exit::Breakpoint(0), "{} rounds are left", t.x[2]);
            });
        }
    });
    let read = |at| space.read::<u64>(VAddr(at)).unwrap();
    assert_eq!(read(WRONG), 0, "elements that two threads had");
    let next = |&at: &u64| Some(read(at)).filter(|&next| next != 0);
    let mut all: Vec<_> =
        std::iter::successors(Some(read(HEAD)), next).take(ELEMENTS as usize + 1).collect();
    all.sort_unstable();
    assert_eq!(all, (0..ELEMENTS).map(element).collect::<Vec<_>>());
}

#[test]
fn a_list_without_locks_stays_whole() {
    check_list(|space| Box::new(Interpreter::new(space, Arc::new(Still))));
}

#[test]
fn the_interpreter_shows_nothing_that_arm_does_not_allow() {
    check(|space| Box::new(Interpreter::new(space, Arc::new(Still))));
}

/// Runs `test` with cores of the recompiler, and makes sure that generated code did it.
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "android")
    )
))]
fn recompiler(test: impl FnOnce(&(dyn Fn(AddressSpace) -> Box<dyn Cpu> + Sync))) {
    let jit = nx2_jit::Jit::new(nx2_jit::Options { often: 1, ..Default::default() })
        .expect("supported recompiler host");
    test(&|space| jit.core(&space, Arc::new(Still)));
    let counts = jit.counts();
    println!("{counts}");
    let translated =
        [nx2_cpu::Op::LdStUnsigned, nx2_cpu::Op::Ldar, nx2_cpu::Op::Stlr, nx2_cpu::Op::Cbz];
    assert!(
        counts.blocks() > 0 && counts.interpreted().iter().all(|(op, _)| !translated.contains(op))
    );
}

#[test]
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "android")
    )
))]
fn a_list_without_locks_stays_whole_in_the_recompiler() {
    recompiler(|core| check_list(core));
}

#[test]
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "android")
    )
))]
fn the_recompiler_shows_nothing_that_arm_does_not_allow() {
    recompiler(|core| check(core));
}
