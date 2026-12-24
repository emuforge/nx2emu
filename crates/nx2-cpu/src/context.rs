//! A guest thread's registers.

use std::num::NonZeroU8;

/// The size is the only field with a value that it cannot have, so `None` is in no other place.
const _: () = assert!(size_of::<Option<Exclusive>>() == size_of::<Exclusive>());

/// The state of a guest thread between two runs. Plain data. Generated code reaches what is first with shorter
/// instructions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ThreadContext {
    /// X0 to X30.
    pub x: [u64; 31],
    /// The stack pointer.
    pub sp: u64,
    /// The address of the next instruction.
    pub pc: u64,
    /// V0 to V31.
    pub v: [u128; 32],
    /// N, Z, C and V in bits 31 to 28, as `MRS Xt, NZCV` gives them.
    pub nzcv: u32,
    /// Floating-point control.
    pub fpcr: u32,
    /// Floating-point status.
    pub fpsr: u32,
    /// The thread's own register, read and written by the program.
    pub tpidr_el0: u64,
    /// Where the thread's IPC buffer and local storage are. Only the kernel sets it.
    pub tpidrro_el0: u64,
    /// The exclusive monitor. The kernel clears it when it takes the core from the thread.
    pub exclusive: Option<Exclusive>,
}

/// What an exclusive load marked.
///
/// `None` is one whose size is 0, and generated code relies on that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exclusive {
    /// The address.
    pub address: u64,
    /// Bytes: 1, 2, 4, 8 or 16.
    pub size: NonZeroU8,
    /// What was there.
    pub value: u128,
    /// Whether anybody has written there since.
    pub mark: nx2_mem::Mark,
}
