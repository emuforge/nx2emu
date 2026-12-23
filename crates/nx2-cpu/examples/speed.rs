//! How fast the interpreter is: a loop of a load, an addition, a store, a count and a branch.
//!
//! ```text
//! perf stat -e instructions:u,cycles:u cargo run --release -p nx2-cpu --example speed
//! ```

use std::sync::Arc;
use std::time::Instant;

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

fn main() {
    let space = AddressSpace::new(PhysicalMemory::new(0x2000), 39);
    space.map(VAddr(0x1000), PAddr(0), 0x1000, Permission::RX).expect("the code");
    space.map(VAddr(0x2000), PAddr(0x1000), 0x1000, Permission::RW).expect("the data");
    // ldr x1, [x0]; add x1, x1, #1; str x1, [x0]; subs x2, x2, #1; b.ne #-16; brk #0
    let code = [0xf940_0001_u32, 0x9100_0421, 0xf900_0001, 0xf100_0442, 0x54ff_ff81, 0xd420_0000];
    space.memory().write(PAddr(0), code);
    let rounds = 20_000_000;
    let mut t = ThreadContext { pc: 0x1000, ..Default::default() };
    (t.x[0], t.x[2]) = (0x2000, rounds);
    let start = Instant::now();
    let exit = Interpreter::new(space.clone(), Arc::new(Still)).run(&mut t, u64::MAX);
    let time = start.elapsed().as_secs_f64();
    assert!(matches!(exit, Exit::Breakpoint(_)), "{exit:?}");
    assert_eq!(space.read::<u64>(VAddr(0x2000)), Ok(rounds));
    println!("{:.1} million instructions a second", rounds as f64 * 5.0 / time / 1e6);
}
