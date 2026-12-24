//! No order of the threads shows a result that Arm does not allow.

mod programs;

use std::sync::Arc;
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

#[test]
fn the_interpreter_shows_nothing_that_arm_does_not_allow() {
    check(|space| Box::new(Interpreter::new(space, Arc::new(Still))));
}
