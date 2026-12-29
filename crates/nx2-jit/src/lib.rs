//! The x86-64 and ARM64 recompilers for the console's processor. They do the same as
//! [`nx2_cpu::Interpreter`], which they are tested against. [`macros`] has the one for the graphics processor's macros.
//!
//! Host-specific code stays in this crate, behind [`nx2_cpu::Cpu`] and [`macros::Program`]. On unsupported hosts,
//! [`Jit::new`] and [`macros::Program::new`] give nothing.

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
mod arm64;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod assembler;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod cache;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod check;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod core;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod fault;
pub mod macros;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod trace;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod translate;
pub mod tsc;

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use nx2_cpu::{Cpu, Op, patterns};
use nx2_mem::AddressSpace;
use nx2_types::Clock;

/// Room for generated code. When it is full, it starts again.
const CODE_SIZE: usize = 1024 << 20;

/// Few blocks run more often than this, and they have nearly all of the runs.
const OFTEN: u32 = 4096;

/// How cores are made.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Run each block in the interpreter too, and panic at the first difference. Only one core runs at a time then.
    pub check: bool,
    /// Emit direct native x86-64/AVX/FMA floating-point arithmetic without per-instruction NaN
    /// payload and `smallest_normal` `FPSR.UFC` interpreter traps (automatically disabled when
    /// `check` is true).
    pub fast_fp: bool,
    /// Bytes for generated code, from 128 KB to 2 GB.
    pub code_size: usize,
    /// How often a block runs until it is made again along the way that its jumps mostly went. 0 is never.
    pub often: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self { check: false, fast_fp: true, code_size: CODE_SIZE, often: OFTEN }
    }
}

/// Makes cores. Those of one address space share their code.
pub struct Jit {
    #[cfg_attr(
        not(any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(
                target_arch = "aarch64",
                any(target_os = "macos", target_os = "linux", target_os = "android")
            )
        )),
        expect(dead_code, reason = "no core is made here")
    )]
    options: Options,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    caches: cache::Caches,
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "android")
    ))]
    caches: arm64::cache::Caches,
    counts: Arc<Counts>,
}

impl Jit {
    /// Nothing for an unsupported host, or an x86-64 processor without BMI1, BMI2, LZCNT, SSE4.2, PCLMULQDQ,
    /// AVX2 or FMA.
    #[must_use]
    pub fn new(options: Options) -> Option<Self> {
        let counts = Counts {
            interpreted: (0..patterns().map(|(op, ..)| op as usize + 1).max()?)
                .map(|_| AtomicU64::new(0))
                .collect(),
            instructions: AtomicU64::new(0),
            faults: AtomicU64::new(0),
            soft_faults: std::array::from_fn(|_| AtomicU64::new(0)),
            checked: AtomicU64::new(0),
            blocks: Arc::default(),
        };
        host_can().then(|| Self {
            options,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            caches: cache::Caches::default(),
            #[cfg(all(
                target_arch = "aarch64",
                any(target_os = "macos", target_os = "linux", target_os = "android")
            ))]
            caches: arm64::cache::Caches::default(),
            counts: Arc::new(counts),
        })
    }

    /// What all cores have done, also after `self` is gone.
    #[must_use]
    pub fn counts(&self) -> Arc<Counts> {
        Arc::clone(&self.counts)
    }

    /// A core that runs code in `space`. `clock` is what the counter registers show.
    #[must_use]
    pub fn core(&self, space: &AddressSpace, clock: Arc<dyn Clock>) -> Box<dyn Cpu> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        return {
            let cache = self.caches.of(space, self.options, &self.counts.blocks);
            let counts = Arc::clone(&self.counts);
            Box::new(core::Core::new(space.clone(), clock, cache, counts, self.options.check))
        };
        #[cfg(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "android")
        ))]
        return {
            let cache = self.caches.of(space, self.options, &self.counts.blocks);
            let counts = Arc::clone(&self.counts);
            Box::new(arm64::core::Core::new(
                space.clone(),
                clock,
                cache,
                counts,
                self.options.check,
            ))
        };
        #[cfg(not(any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(
                target_arch = "aarch64",
                any(target_os = "macos", target_os = "linux", target_os = "android")
            )
        )))]
        return Box::new(nx2_cpu::Interpreter::new(space.clone(), clock));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
use arm64::host_can;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use translate::host_can;
#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "android")
    )
)))]
fn host_can() -> bool {
    false
}

/// What the cores have done.
pub struct Counts {
    interpreted: Box<[AtomicU64]>,
    instructions: AtomicU64,
    faults: AtomicU64,
    /// Breakdown of soft/hard faults: `[0=hw_or_atomic, 1=range_tbi, 2=cross_page, 3=read_perm, 4=write_perm]`.
    soft_faults: [AtomicU64; 5],
    checked: AtomicU64,
    blocks: Arc<AtomicU64>,
}

impl Counts {
    /// The operations that the interpreter did, and how often. The most frequent comes first.
    #[must_use]
    pub fn interpreted(&self) -> Vec<(Op, u64)> {
        let mut ops: Vec<Op> = Vec::new();
        patterns().for_each(|(op, ..)| {
            if !ops.contains(&op) {
                ops.push(op);
            }
        });
        let mut all: Vec<_> =
            ops.into_iter().map(|op| (op, self.interpreted[op as usize].load(Relaxed))).collect();
        all.retain(|(_, count)| *count != 0);
        all.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        all
    }

    /// All instructions that ran, also those in the interpreter. The mode that checks does not count them.
    #[must_use]
    pub fn instructions(&self) -> u64 {
        self.instructions.load(Relaxed)
    }

    /// Blocks that were made. One that was taken away counts again.
    #[must_use]
    pub fn blocks(&self) -> u64 {
        self.blocks.load(Relaxed)
    }

    /// Accesses that the host did not allow. The interpreter did them, or gave the guest's fault.
    #[must_use]
    pub fn faults(&self) -> u64 {
        self.faults.load(Relaxed)
    }

    /// Runs of blocks that were the same in both.
    #[must_use]
    pub fn checked(&self) -> u64 {
        self.checked.load(Relaxed)
    }
}

impl fmt::Display for Counts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let interpreted = self.interpreted();
        let sum: u64 = interpreted.iter().map(|(_, count)| count).sum();
        writeln!(
            f,
            "{} blocks, {} faults (hw/at={}, range={}, cross={}, rd_perm={}, wr_perm={}), {} checked",
            self.blocks(),
            self.faults(),
            self.soft_faults[0].load(Relaxed),
            self.soft_faults[1].load(Relaxed),
            self.soft_faults[2].load(Relaxed),
            self.soft_faults[3].load(Relaxed),
            self.soft_faults[4].load(Relaxed),
            self.checked()
        )?;
        let all = self.instructions();
        let part = sum as f64 * 100.0 / all.max(1) as f64;
        if all == 0 {
            write!(f, "{sum} instructions were for the interpreter:")?;
        } else {
            write!(f, "{sum} of {all} instructions ({part:.3}%) were for the interpreter:")?;
        }
        interpreted.iter().take(80).try_for_each(|(op, count)| write!(f, " {op:?} {count}"))
    }
}

/// The flags of FPSR that generated code may have different from the interpreter's `fpsr`. There are some only when FPCR wants
/// small numbers to be zero, as the host has other rules for its flags then: a result that became zero is inexact too, a
/// small operand next to NaN or an infinite one is not told, and an instruction that stops at a small operand can have set
/// the flags for an invalid operation and a division by zero already.
#[must_use]
pub fn unsure_flags(fpcr: u32, fpsr: u32) -> u32 {
    const INVALID: u32 = 1;
    const DIVIDED_BY_ZERO: u32 = 1 << 1;
    const UNDERFLOW: u32 = 1 << 3;
    const INEXACT: u32 = 1 << 4;
    const SMALL_OPERAND: u32 = 1 << 7;
    if fpcr >> 24 & 1 == 0 {
        return 0;
    }
    let mut unsure = 0;
    if fpsr & UNDERFLOW != 0 {
        unsure |= INEXACT;
    }
    if fpsr & SMALL_OPERAND != 0 {
        unsure |= SMALL_OPERAND | INVALID | DIVIDED_BY_ZERO;
    }
    unsure
}
