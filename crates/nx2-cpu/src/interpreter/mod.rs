//! The interpreter: exact and simple. The recompiler is tested against it.

mod crypto;
mod fp;
mod integer;
mod memory;
mod simd;
mod system;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod vector_tests;

use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, OnceLock};

use nx2_mem::AddressSpace;
use nx2_types::{Clock, VAddr};

use crate::{Cpu, Exit, Halt, Op, ThreadContext, decode};

/// A core that runs one instruction after another.
pub struct Interpreter {
    space: AddressSpace,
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

/// Sees each instruction before it is done.
pub type Observer = Box<dyn Fn(&AddressSpace, &ThreadContext, u32) + Send + Sync>;

static OBSERVER: OnceLock<Observer> = OnceLock::new();

/// For development tools that count or record what a program does: from now on, every interpreter of this process calls
/// `observer`. It can be set once.
pub fn observe(observer: Observer) {
    assert!(OBSERVER.set(observer).is_ok(), "there is an observer already");
}

/// `count` bits of `word` from bit `low`.
const fn bits(word: u32, low: u32, count: u32) -> u32 {
    word >> low & ((1 << count) - 1)
}

const fn bit(word: u32, n: u32) -> bool {
    word >> n & 1 == 1
}

/// The low `size` bits of `value` as a signed number, in 64 bits.
const fn sign_extend(value: u64, size: u32) -> u64 {
    ((value << (64 - size)) as i64 >> (64 - size)) as u64
}

/// Whether a condition holds: EQ is 0, and AL and NV are 14 and 15.
fn condition(t: &ThreadContext, code: u32) -> bool {
    let [v, c, z, n] = [28, 29, 30, 31].map(|n| bit(t.nzcv, n));
    let holds = match code >> 1 {
        0 => z,
        1 => c,
        2 => n,
        3 => v,
        4 => c && !z,
        5 => n == v,
        6 => n == v && !z,
        _ => return true,
    };
    holds != (code & 1 == 1)
}

impl ThreadContext {
    /// Xn, or zero for 31.
    fn x(&self, n: u32) -> u64 {
        self.x.get(n as usize).copied().unwrap_or(0)
    }

    fn set_x(&mut self, n: u32, value: u64) {
        if let Some(register) = self.x.get_mut(n as usize) {
            *register = value;
        }
    }

    /// Xn, or the stack pointer for 31.
    fn x_or_sp(&self, n: u32) -> u64 {
        self.x.get(n as usize).copied().unwrap_or(self.sp)
    }

    fn set_x_or_sp(&mut self, n: u32, value: u64) {
        *self.x.get_mut(n as usize).unwrap_or(&mut self.sp) = value;
    }
}

impl Interpreter {
    /// Does one instruction. `t.pc` is at it, and the result is the address of the next.
    fn step(&self, t: &mut ThreadContext, word: u32) -> Result<u64, Exit> {
        let next = t.pc.wrapping_add(4);
        let op = decode(word).ok_or(Exit::Undefined(word))?;
        let jump = |bits_: u32, size| t.pc.wrapping_add(sign_extend(bits_.into(), size) << 2);
        let register = bits(word, 0, 5);
        match op {
            Op::B => {
                let target = jump(bits(word, 0, 26), 26);
                if bit(word, 31) {
                    t.set_x(30, next);
                }
                return Ok(target);
            }
            Op::BCond => {
                let target = jump(bits(word, 5, 19), 19);
                return Ok(if condition(t, bits(word, 0, 4)) { target } else { next });
            }
            Op::Cbz => {
                let target = jump(bits(word, 5, 19), 19);
                let value = if bit(word, 31) { t.x(register) } else { t.x(register) & 0xffff_ffff };
                return Ok(if (value == 0) != bit(word, 24) { target } else { next });
            }
            Op::Tbz => {
                let target = jump(bits(word, 5, 14), 14);
                let n = bits(word, 31, 1) << 5 | bits(word, 19, 5);
                return Ok(if (t.x(register) >> n & 1 == 1) == bit(word, 24) {
                    target
                } else {
                    next
                });
            }
            Op::BranchReg => {
                // Pointer authentication is off, as in the base. RETAA and RETAB name no register.
                let kind = bits(word, 21, 2);
                let target =
                    if kind == 2 && bit(word, 11) { t.x(30) } else { t.x(bits(word, 5, 5)) };
                if kind == 1 {
                    t.set_x(30, next);
                }
                return Ok(target);
            }
            Op::Svc => {
                t.pc = next;
                return Err(Exit::Svc(bits(word, 5, 16) as u16));
            }
            Op::Brk => return Err(Exit::Breakpoint(bits(word, 5, 16) as u16)),
            Op::Hint | Op::IcIvau => {}
            Op::Clrex => t.exclusive = None,
            Op::Barrier => fence(Ordering::SeqCst),
            Op::Mrs => self.mrs(t, word)?,
            Op::Msr => Self::msr(t, word)?,
            _ => {
                if !integer::execute(t, op, word)
                    && !self.access(t, op, word)?
                    && !simd::execute(t, op, word)
                    && !fp::execute(t, op, word)
                    && !crypto::execute(t, op, word)
                {
                    return Err(Exit::Undefined(word));
                }
            }
        }
        Ok(next)
    }
}

impl Cpu for Interpreter {
    fn run(&mut self, thread: &mut ThreadContext, budget: u64) -> Exit {
        let observer = OBSERVER.get();
        for _ in 0..budget {
            if self.halt.take() {
                break;
            }
            let mut word = [0; 4];
            if let Err(fault) = self.space.fetch(VAddr(thread.pc), &mut word) {
                return Exit::MemoryFault(fault);
            }
            if let Some(observer) = observer {
                observer(&self.space, thread, u32::from_le_bytes(word));
            }
            match self.step(thread, u32::from_le_bytes(word)) {
                Ok(next) => thread.pc = next,
                Err(exit) => return exit,
            }
        }
        Exit::Preempted
    }

    fn halt(&self) -> Halt {
        self.halt.clone()
    }

    fn invalidate(&mut self, _start: VAddr, _size: u64) {}
}
