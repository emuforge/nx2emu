//! The process, and what `GetInfo` says of it.

use nx2_cpu::ThreadContext;
use nx2_types::{PAGE_SIZE, VAddr};

use crate::capabilities::Capabilities;
use crate::handles::{CURRENT_PROCESS, CURRENT_THREAD, Handles, Target};
use crate::memory::{Memory, REMOTE_MEMORY_SIZE};
use crate::results::*;
use crate::threads::{ThreadId, Threads};

/// The process's number. Applications have one above those of the system (it is a guess, and any is as good).
pub const PROCESS_NUMBER: u64 = 0x51;
/// How many threads there can be (upstream `k_resource_limit.cpp`).
pub const MOST_THREADS: usize = 800;
/// Bytes of a thread's own storage. Several share a page.
const STORAGE_SIZE: u64 = 0x200;
/// Where a thread's handle is in its storage.
const STORAGE_HANDLE: u64 = 0x110;

/// A module in memory.
pub struct Module {
    pub name: &'static str,
    pub start: u64,
    pub end: u64,
}

/// The program that runs.
pub struct Process {
    pub program_id: u64,
    pub memory: Memory,
    pub capabilities: Capabilities,
    pub handles: Handles,
    pub modules: Vec<Module>,
    /// The core for threads that name none.
    pub core: usize,
    /// Storage that no thread has now.
    free_storage: Vec<VAddr>,
    /// Storage of the process itself.
    storage: VAddr,
    /// Random numbers for the program: they come from the host's clock, and nothing else here is random.
    pub entropy: [u64; 4],
    random: u64,
    /// Its state changed, and `ResetSignal` was not called since.
    pub signalled: bool,
    /// Peak values observed for `GetResourceLimitPeakValue` (memory, threads, events, transfer mem, sessions).
    pub peaks: [u64; 5],
}

impl Process {
    pub fn new(
        program_id: u64,
        memory: Memory,
        capabilities: Capabilities,
        core: usize,
        seed: u64,
    ) -> Result<Self> {
        let mut this = Self {
            program_id,
            memory,
            capabilities,
            handles: Handles::new(capabilities.handles),
            modules: Vec::new(),
            core,
            free_storage: Vec::new(),
            storage: VAddr(0),
            entropy: [0; 4],
            random: seed,
            signalled: true,
            peaks: [0; 5],
        };
        this.storage = this.take_storage()?;
        this.entropy = std::array::from_fn(|_| this.random());
        Ok(this)
    }

    /// The next random number (SplitMix64).
    fn random(&mut self) -> u64 {
        self.random = self.random.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.random ^ self.random >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    fn take_storage(&mut self) -> Result<VAddr> {
        if self.free_storage.is_empty() {
            let page = self.memory.map_thread_local()?;
            let parts = (0..PAGE_SIZE / STORAGE_SIZE).rev();
            self.free_storage.extend(parts.map(|n| page.add(n * STORAGE_SIZE)));
        }
        let storage = self.free_storage.pop().expect("a page was just added");
        self.memory.space.copy_in(storage, &[0; STORAGE_SIZE as usize]).expect("it is mapped");
        Ok(storage)
    }

    /// Makes a thread with a handle. `register` is what its X0 is.
    pub fn create_thread(
        &mut self,
        threads: &mut Threads,
        entry: u64,
        register: u64,
        stack: u64,
        priority: i32,
        core: usize,
    ) -> Result<(ThreadId, u32)> {
        check(threads.alive() < MOST_THREADS, LIMIT_REACHED)?;
        let storage = self.take_storage()?;
        let mut context = ThreadContext {
            pc: entry,
            sp: stack,
            tpidrro_el0: storage.0,
            ..ThreadContext::default()
        };
        context.x[0] = register;
        // The console leaves a random odd number here (upstream `k_thread.cpp`).
        context.x[18] = self.random() | 1;
        let id = threads.create(context, priority, core, storage);
        let handle = self.handles.add(Target::Thread(id)).inspect_err(|_| {
            threads.all.remove(id);
            self.free_storage.push(storage);
        })?;
        let at = storage.add(STORAGE_HANDLE);
        self.memory.space.write(at, handle).expect("it is mapped");
        Ok((id, handle))
    }

    /// Frees what a thread that ended had.
    pub fn end_thread(&mut self, threads: &mut Threads, id: ThreadId) {
        self.free_storage.push(threads.get(id).storage);
        self.forget_thread(threads, id);
    }

    /// Removes a thread that ended when no handle is left.
    pub fn forget_thread(&self, threads: &mut Threads, id: ThreadId) {
        let ended = threads.get(id).state == crate::threads::State::Exited;
        if ended && !self.handles.any(Target::Thread(id)) {
            // It let go of nothing: the console gives this to those that wait for its locks.
            threads.remove(id, INVALID_STATE.0.into());
        }
    }

    /// The thread of a handle. `current` is the one that asks.
    pub fn thread(&self, handle: u32, current: ThreadId) -> Result<ThreadId> {
        match (handle, self.handles.get(handle)) {
            (CURRENT_THREAD, _) => Ok(current),
            (_, Some(Target::Thread(id))) => Ok(id),
            _ => Err(INVALID_HANDLE),
        }
    }

    /// Whether a handle is the process's.
    pub fn is_process(&self, handle: u32) -> Result<()> {
        let is = handle == CURRENT_PROCESS || self.handles.get(handle) == Some(Target::Process);
        check(is, INVALID_HANDLE)
    }

    /// The module that an address is in, for the log.
    pub fn place(&self, at: u64) -> String {
        match self.modules.iter().find(|module| (module.start..module.end).contains(&at)) {
            Some(module) => format!("{}+{:#x}", module.name, at - module.start),
            None => format!("{at:#x}"),
        }
    }

    /// `GetInfo` (upstream `svc_info.cpp`). `None` is a number that is not known.
    pub fn info(
        &mut self,
        threads: &Threads,
        (kind, handle, sub): (u32, u32, u64),
        (current, core, now): (ThreadId, usize, u64),
    ) -> Option<Result<u64>> {
        let regions = &self.memory.regions;
        let usage = &self.memory.usage;
        let size = |range: &std::ops::Range<u64>| range.end - range.start;
        // Those of a process come first.
        let value = match kind {
            0 => self.capabilities.cores,
            1 => self.capabilities.priorities,
            2 => regions.alias.start,
            3 => size(&regions.alias),
            4 => regions.heap.start,
            5 => size(&regions.heap),
            // All of the application's memory, leaving out the Switch 2 remote memory its pool also backs
            // (upstream `WithoutRemoteMemory` in `svc_info.cpp`).
            6 => (usage.total() + self.memory.left()).saturating_sub(REMOTE_MEMORY_SIZE),
            7 => usage.total(),
            12 => regions.aslr.start,
            13 => size(&regions.aslr),
            14 => regions.stack.start,
            15 => size(&regions.stack),
            16 => usage.system_resource,
            // How much of the system resource holds page tables. Ours are not in it, so this is a guess.
            17 => 0,
            18 => self.program_id,
            20 => self.storage.0,
            21 => (usage.non_system() + self.memory.left()).saturating_sub(REMOTE_MEMORY_SIZE),
            22 => usage.non_system(),
            // Whether it is an application.
            23 => 1,
            24 => (MOST_THREADS - threads.alive()) as u64,
            // How much larger the alias region was made.
            28 => 0,
            // Switch 2: where the program places memory itself (upstream row N7).
            29 => regions.alias.start + size(&regions.alias) / 2,
            30 => size(&regions.alias) / 2,
            // Switch 2: remote memory size and used bytes (upstream `Nx2RemoteMemorySize`, game-agnostic).
            31 => REMOTE_MEMORY_SIZE,
            32 => 0,
            // Switch 2: the step for modules and mappings (row N8).
            33 => PAGE_SIZE,
            _ => return self.other_info(threads, (kind, handle, sub), (current, core, now)),
        };
        Some(
            check(sub == 0, INVALID_ENUM_VALUE)
                .and_then(|()| self.is_process(handle))
                .map(|()| value),
        )
    }

    /// The part of `GetInfo` that is not of a process.
    fn other_info(
        &mut self,
        threads: &Threads,
        (kind, handle, sub): (u32, u32, u64),
        (current, core, now): (ThreadId, usize, u64),
    ) -> Option<Result<u64>> {
        let without_handle = check(handle == 0, INVALID_HANDLE);
        let this_core = sub == core as u64;
        Some(match kind {
            // Whether a debugger is there.
            8 => Ok(0),
            9 => without_handle
                .and_then(|()| check(sub == 0, INVALID_COMBINATION))
                .and_then(|()| self.handles.add(Target::Limits).map(u64::from)),
            10 => without_handle
                .and_then(|()| check(sub == u64::MAX || this_core, INVALID_COMBINATION))
                .map(|()| threads.idle[core]),
            11 => without_handle
                .and_then(|()| check(sub < 4, INVALID_COMBINATION))
                .map(|()| self.entropy[sub as usize]),
            // Privileged process ID bounds (upstream `svc_info.cpp`).
            19 => without_handle.and(match sub {
                0 => Ok(0),
                1 => Ok(64),
                _ => Err(INVALID_COMBINATION),
            }),
            // The ticks of a thread: in all, or on one core, which is only known for the asking thread's turn.
            25 => self.thread(handle, current).and_then(|id| {
                check(sub == u64::MAX || sub < crate::CORES as u64, INVALID_COMBINATION)?;
                let turn = if id == current { threads.turn(core, now) } else { 0 };
                Ok(match sub {
                    u64::MAX => threads.get(id).ticks + turn,
                    _ if this_core => turn,
                    _ => 0,
                })
            }),
            // Asked by no program that was seen. What they are is not known, and 0 is the reference guess.
            37 | 38 => Ok(0),
            // MesosphereMeta (65000): KernelVersion = 0, IsKTraceEnabled = 1, IsSingleStepEnabled = 2.
            65000 => without_handle.and(match sub {
                0 => Ok(19 << 4),
                1 | 2 => Ok(0),
                _ => Err(INVALID_COMBINATION),
            }),
            // MesosphereCurrentProcess (65001): returns a new handle to the current process.
            65001 => without_handle
                .and_then(|()| check(sub == 0, INVALID_COMBINATION))
                .and_then(|()| self.handles.add(Target::Process).map(u64::from)),
            _ => return None,
        })
    }
}
