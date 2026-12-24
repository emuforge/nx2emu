//! The x86-64 recompiler for the console's processor. It does the same as
//! [`nx2_cpu::Interpreter`], which it is tested against.
//!
//! Host-specific code stays in this crate, behind [`nx2_cpu::Cpu`]. It is for Linux on x86-64, and [`Jit`] does not exist on
//! other hosts.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod cache;
mod check;
mod core;
mod fault;
mod translate;

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use nx2_cpu::{Cpu, Op, patterns};
use nx2_mem::AddressSpace;
use nx2_types::Clock;

use cache::Cache;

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
    options: Options,
    /// By the address of their view.
    caches: Mutex<Vec<(usize, Weak<Cache>)>>,
    counts: Arc<Counts>,
}

impl Jit {
    /// Nothing for a processor without BMI1, BMI2 or LZCNT.
    #[must_use]
    pub fn new(options: Options) -> Option<Self> {
        let counts = Counts {
            interpreted: (0..patterns().map(|(op, ..)| op as usize + 1).max()?)
                .map(|_| AtomicU64::new(0))
                .collect(),
            faults: AtomicU64::new(0),
            checked: AtomicU64::new(0),
            blocks: Arc::default(),
        };
        translate::host_can().then(|| Self {
            options,
            caches: Mutex::default(),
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
        let view = space.host_view() as usize;
        let mut caches = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        caches.retain(|(_, cache)| cache.strong_count() != 0);
        let known =
            caches.iter().find(|(of, _)| *of == view).and_then(|(_, cache)| cache.upgrade());
        let cache = known.unwrap_or_else(|| {
            let cache =
                Arc::new(Cache::new(self.options.code_size, Arc::clone(&self.counts.blocks)));
            let shared = Arc::downgrade(&cache);
            space.on_change(move |at, size| {
                if let Some(cache) = shared.upgrade() {
                    cache.invalidate(at.0, size);
                }
            });
            caches.push((view, Arc::downgrade(&cache)));
            cache
        });
        let counts = Arc::clone(&self.counts);
        Box::new(core::Core::new(space.clone(), clock, cache, counts, self.options.check))
    }
}

/// What the cores have done.
pub struct Counts {
    interpreted: Box<[AtomicU64]>,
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
        write!(f, "{sum} instructions were for the interpreter:")?;
        interpreted.iter().take(25).try_for_each(|(op, count)| write!(f, " {op:?} {count}"))
    }
}
