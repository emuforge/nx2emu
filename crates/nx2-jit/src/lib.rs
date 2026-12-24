//! The x86-64 recompiler for the console's processor. It does the same as
//! [`nx2_cpu::Interpreter`], which it is tested against.
//!
//! Host-specific code stays in this crate, behind [`nx2_cpu::Cpu`]. It is for Linux on x86-64, and elsewhere [`Jit::new`]
//! gives nothing.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod cache;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod check;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod core;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod fault;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod trace;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod translate;

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use nx2_cpu::{Cpu, Op, patterns};
use nx2_mem::AddressSpace;
use nx2_types::Clock;

/// Room for generated code. When it is full, it starts again.
const CODE_SIZE: usize = 256 << 20;

/// How cores are made.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Run each block in the interpreter too, and panic at the first difference. Only one core runs at a time then.
    pub check: bool,
    /// Bytes for generated code.
    pub code_size: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { check: false, code_size: CODE_SIZE }
    }
}

/// Makes cores. Those of one address space share their code.
pub struct Jit {
    #[cfg_attr(
        not(all(target_os = "linux", target_arch = "x86_64")),
        expect(dead_code, reason = "no core is made here")
    )]
    options: Options,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    caches: cache::Caches,
    counts: Arc<Counts>,
}

impl Jit {
    /// Nothing for a host that is not Linux on x86-64, or a processor without BMI1, BMI2, LZCNT, SSE4.1 or FMA.
    #[must_use]
    pub fn new(options: Options) -> Option<Self> {
        let counts = Counts {
            interpreted: (0..patterns().map(|(op, ..)| op as usize + 1).max()?)
                .map(|_| AtomicU64::new(0))
                .collect(),
            instructions: AtomicU64::new(0),
            faults: AtomicU64::new(0),
            checked: AtomicU64::new(0),
            blocks: Arc::default(),
        };
        host_can().then(|| Self {
            options,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            caches: cache::Caches::default(),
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
            let cache = self.caches.of(space, self.options.code_size, &self.counts.blocks);
            let counts = Arc::clone(&self.counts);
            Box::new(core::Core::new(space.clone(), clock, cache, counts, self.options.check))
        };
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        return Box::new(nx2_cpu::Interpreter::new(space.clone(), clock));
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use translate::host_can;
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn host_can() -> bool {
    false
}

/// What the cores have done.
pub struct Counts {
    interpreted: Box<[AtomicU64]>,
    instructions: AtomicU64,
    faults: AtomicU64,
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
            "{} blocks, {} faults, {} checked",
            self.blocks(),
            self.faults(),
            self.checked()
        )?;
        let all = self.instructions();
        let part = sum as f64 * 100.0 / all.max(1) as f64;
        write!(f, "{sum} of {all} instructions ({part:.3}%) were for the interpreter:")?;
        interpreted.iter().take(80).try_for_each(|(op, count)| write!(f, " {op:?} {count}"))
    }
}
