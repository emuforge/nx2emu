//! The programs of the graphics processor's macro engine, of Turing and later: their instructions, and x86-64 code made of
//! them. An instruction has 96 bits: two operations on 24 registers, and two outputs.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-FileCopyrightText: Copyright © 2022 Collabora Ltd.
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: MIT
//
// `Decode` and what is around it in `video_core/macro_turing.h` (upstream reference), which has it from Mesa's `mme_tu104_sim.c` and
// `mme_tu104.c` (MIT).

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod program;

use std::fmt;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use program::Program;

/// Instructions that a call may run. More is taken for a loop without an end.
pub const LONGEST: u32 = 1_000_000;

/// What a macro reaches outside of itself.
pub trait Host {
    /// The registers of its class.
    fn registers(&self) -> Registers<'_>;
    /// Reads a register that [`Registers::fast_read`] marked as not directly readable (e.g. a
    /// back-owned register synced lazily from the split back). Defaults to `registers().get(method)`.
    fn read_register(&mut self, method: u32) -> u32 {
        self.registers().get(method)
    }
    /// Writes a method. It can add to the end of `fifo`, which the macro reads its parameters from, and change `data`. `false`
    /// for a method that a macro cannot write, which ends it.
    fn write(&mut self, method: u32, value: u32, fifo: &mut Vec<u32>, data: &mut [u32]) -> bool;
    /// So many writes were left out, as [`Registers::unchanged`] allows.
    fn left_out(&mut self, count: u32) {
        let _ = count;
    }
}

/// `FastAccess`: registers that code reads itself.
#[derive(Clone, Copy)]
pub struct Registers<'a> {
    /// By method. The others are 0.
    pub values: &'a [u32],
    /// Per-register fast-read mask (`fast_read_mask`): when `Some(mask)`, registers with
    /// `mask[method] == 0` call [`Host::read_register`] instead of reading `values[method]`
    /// directly. `None` means all registers in `values` are directly readable.
    pub fast_read: Option<&'a [u8]>,
    /// Which writes may be left out.
    pub unchanged: Option<Unchanged<'a>>,
}

/// Writes that do nothing when the register has the value already.
#[derive(Clone, Copy)]
pub struct Unchanged<'a> {
    /// Not 0 for the methods that this is true for.
    pub methods: &'a [u8],
    /// Values that have to be the same, too.
    pub shadow: Option<&'a [u32]>,
}

impl Registers<'_> {
    /// The value of a register.
    #[must_use]
    pub fn get(&self, method: u32) -> u32 {
        self.values.get(method as usize).copied().unwrap_or(0)
    }
}

/// Why a macro was stopped. What it did before stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[expect(missing_docs, reason = "each has its text")]
pub enum Error {
    FifoUnderflow = 1,
    InvalidSource,
    InvalidDestination,
    UnsupportedExtended,
    InvalidMerge,
    InvalidLoop,
    DataRamReadOutOfBounds,
    DataRamWriteOutOfBounds,
    InvalidOutput,
    UnsupportedEmit,
    OutsideCode,
    StepLimit,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Error {
    const ALL: [Self; 12] = [
        Self::FifoUnderflow,
        Self::InvalidSource,
        Self::InvalidDestination,
        Self::UnsupportedExtended,
        Self::InvalidMerge,
        Self::InvalidLoop,
        Self::DataRamReadOutOfBounds,
        Self::DataRamWriteOutOfBounds,
        Self::InvalidOutput,
        Self::UnsupportedEmit,
        Self::OutsideCode,
        Self::StepLimit,
    ];
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::FifoUnderflow => "it needs more parameters",
            Self::InvalidSource => "it reads register 30 or 31",
            Self::InvalidDestination => "it writes a register that there is not",
            Self::UnsupportedExtended => "an extended operation that is not known",
            Self::InvalidMerge => "it puts bits behind the end of a word",
            Self::InvalidLoop => "a loop inside a loop",
            Self::DataRamReadOutOfBounds => "it reads behind its data",
            Self::DataRamWriteOutOfBounds => "it writes behind its data",
            Self::InvalidOutput => "an output that is not known",
            Self::UnsupportedEmit => "it writes a method that it cannot",
            Self::OutsideCode => "it leaves its code",
            Self::StepLimit => "it does not end",
        })
    }
}

/// The fields of an instruction, those of its two operations and two outputs in pairs.
#[derive(Clone, Copy, Debug)]
pub struct Instruction {
    /// The macro ends after the next instruction.
    pub end: bool,
    /// Which operations and outputs depend on the predicate, see [`Instruction::mask`].
    pub mode: u32,
    /// The register of the predicate.
    pub predicate: u32,
    /// What the operations do.
    pub op: [u32; 2],
    /// The register for the result.
    pub to: [u32; 2],
    /// The first operand.
    pub a: [u32; 2],
    /// The second operand.
    pub b: [u32; 2],
    /// A number of 16 bits.
    pub imm: [u32; 2],
    /// What an output takes the method from. 0 is for none, as with the value.
    pub method: [u32; 2],
    /// What an output takes the value from.
    pub emit: [u32; 2],
}

impl Instruction {
    /// Of three words as they were loaded: the first has the highest bits.
    #[must_use]
    pub fn new(words: [u32; 3]) -> Self {
        let bits = u128::from(words[2]) | u128::from(words[1]) << 32 | u128::from(words[0]) << 64;
        let field = |low: u32, count: u32| (bits >> low) as u32 & ((1 << count) - 1);
        Self {
            end: field(0, 1) == 1,
            mode: field(1, 4),
            predicate: field(5, 5),
            op: [field(10, 5), field(46, 5)],
            to: [field(15, 5), field(51, 5)],
            a: [field(20, 5), field(56, 5)],
            b: [field(25, 5), field(61, 5)],
            imm: [field(30, 16), field(66, 16)],
            method: [field(82, 3), field(89, 3)],
            emit: [field(85, 4), field(92, 4)],
        }
    }

    /// Whether it takes the next parameter as its load `i`.
    #[must_use]
    pub fn loads(&self, i: u32) -> bool {
        let (register, output) = (28 + i, 3 + i);
        self.predicate == register
            || self.a.contains(&register)
            || self.b.contains(&register)
            || self.method.contains(&output)
            || self.emit.contains(&output)
    }

    /// Which of the two operations and two outputs happen, one bit each.
    #[must_use]
    pub fn mask(&self, predicate: bool) -> u32 {
        const MODES: [&[u8; 4]; 16] = [
            b"UUUU", b"TTTT", b"FFFF", b"TTUU", b"FFUU", b"TFUU", b"TUUU", b"FUUU", b"UUTT",
            b"UUTF", b"UUTU", b"UUFT", b"UUFF", b"UUFU", b"UUUT", b"UUUF",
        ];
        // T is left out when the predicate is true, and F when it is false.
        let not = if predicate { b'T' } else { b'F' };
        let mode = MODES[self.mode as usize & 15];
        (0..4).filter(|i| mode[*i] != not).map(|i| 1 << i).sum()
    }

    /// How far a branch goes: 13 bits with a sign. `None` ends the macro.
    #[must_use]
    pub fn branch(&self, lane: usize) -> Option<i32> {
        let offset = ((self.imm[lane] << 19) as i32) >> 19;
        (offset != -4096).then_some(offset)
    }
}

/// Nothing is made for this host.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub struct Program(std::convert::Infallible);

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[expect(missing_docs, reason = "it is the same as for the host that it is for")]
impl Program {
    #[must_use]
    pub fn new(_: &[Instruction]) -> Option<Self> {
        None
    }

    pub fn run<H: Host>(
        &self,
        _: u32,
        _: u32,
        _: &mut Vec<u32>,
        _: &mut [u32],
        _: &mut H,
    ) -> Result<(), Error> {
        match self.0 {}
    }

    pub fn run_slice<H: Host>(
        &self,
        _: u32,
        _: u32,
        _: &[u32],
        _: &mut Vec<u32>,
        _: &mut [u32],
        _: &mut H,
    ) -> Result<(), Error> {
        match self.0 {}
    }
}
