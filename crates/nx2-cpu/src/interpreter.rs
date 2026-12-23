//! The interpreter: exact and simple. The recompiler is tested against it.

use std::sync::Arc;

use nx2_mem::AddressSpace;
use nx2_types::{Clock, VAddr};

use crate::{Cpu, Exit, Halt, ThreadContext};

/// A core that runs one instruction after another.
pub struct Interpreter {
    space: AddressSpace,
    #[expect(dead_code, reason = "the counter registers are not written yet")]
    clock: Arc<dyn Clock>,
    halt: Halt,
}

impl Interpreter {
    /// A core that runs code in `space`. `clock` is what the counter registers show.
    #[must_use]
    pub fn new(space: AddressSpace, clock: Arc<dyn Clock>) -> Self {
        Self { space, clock, halt: Halt::default() }
    }
}

impl Cpu for Interpreter {
    fn run(&mut self, thread: &mut ThreadContext, budget: u64) -> Exit {
        for _ in 0..budget {
            if self.halt.take() {
                break;
            }
            let mut word = [0; 4];
            if let Err(fault) = self.space.fetch(VAddr(thread.pc), &mut word) {
                return Exit::MemoryFault(fault);
            }
            let word = u32::from_le_bytes(word);
            match word {
                0xd503_201f => thread.pc += 4,
                _ if word & 0xffe0_001f == 0xd400_0001 => {
                    thread.pc += 4;
                    return Exit::Svc((word >> 5) as u16);
                }
                _ if word & 0xffe0_001f == 0xd420_0000 => {
                    return Exit::Breakpoint((word >> 5) as u16);
                }
                _ => return Exit::Undefined(word),
            }
        }
        Exit::Preempted
    }

    fn halt(&self) -> Halt {
        self.halt.clone()
    }

    fn invalidate(&mut self, _start: VAddr, _size: u64) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use nx2_mem::{Fault, FaultKind, Permission, PhysicalMemory};
    use nx2_types::PAddr;

    struct Still;
    impl Clock for Still {
        fn ticks(&self) -> u64 {
            0
        }
        fn unix_seconds(&self) -> i64 {
            0
        }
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
}
