//! System calls: their names, and what each does with a thread's registers.

use nx2_types::VAddr;

use crate::blocks::attribute;
use crate::handles::Target;
use crate::machine::Machine;
use crate::memory::Memory;
use crate::results::*;
use crate::threads::{On, ThreadId, Waitable, Yield};
use crate::waits::Caller;
use crate::{CORES, Stopped};

/// The name of a system call.
pub const fn name(number: u16) -> Option<&'static str> {
    Some(match number {
        0x01 => "SetHeapSize",
        0x02 => "SetMemoryPermission",
        0x03 => "SetMemoryAttribute",
        0x04 => "MapMemory",
        0x05 => "UnmapMemory",
        0x06 => "QueryMemory",
        0x07 => "ExitProcess",
        0x08 => "CreateThread",
        0x09 => "StartThread",
        0x0a => "ExitThread",
        0x0b => "SleepThread",
        0x0c => "GetThreadPriority",
        0x0d => "SetThreadPriority",
        0x0e => "GetThreadCoreMask",
        0x0f => "SetThreadCoreMask",
        0x10 => "GetCurrentProcessorNumber",
        0x11 => "SignalEvent",
        0x12 => "ClearEvent",
        0x13 => "MapSharedMemory",
        0x14 => "UnmapSharedMemory",
        0x15 => "CreateTransferMemory",
        0x16 => "CloseHandle",
        0x17 => "ResetSignal",
        0x18 => "WaitSynchronization",
        0x19 => "CancelSynchronization",
        0x1a => "ArbitrateLock",
        0x1b => "ArbitrateUnlock",
        0x1c => "WaitProcessWideKeyAtomic",
        0x1d => "SignalProcessWideKey",
        0x1e => "GetSystemTick",
        0x1f => "ConnectToNamedPort",
        0x20 => "SendSyncRequestLight",
        0x21 => "SendSyncRequest",
        0x22 => "SendSyncRequestWithUserBuffer",
        0x23 => "SendAsyncRequestWithUserBuffer",
        0x24 => "GetProcessId",
        0x25 => "GetThreadId",
        0x26 => "Break",
        0x27 => "OutputDebugString",
        0x28 => "ReturnFromException",
        0x29 => "GetInfo",
        0x2a => "FlushEntireDataCache",
        0x2b => "FlushDataCache",
        0x2c => "MapPhysicalMemory",
        0x2d => "UnmapPhysicalMemory",
        0x2e => "GetDebugFutureThreadInfo",
        0x2f => "GetLastThreadInfo",
        0x30 => "GetResourceLimitLimitValue",
        0x31 => "GetResourceLimitCurrentValue",
        0x32 => "SetThreadActivity",
        0x33 => "GetThreadContext3",
        0x34 => "WaitForAddress",
        0x35 => "SignalToAddress",
        0x36 => "SynchronizePreemptionState",
        0x37 => "GetResourceLimitPeakValue",
        0x40 => "CreateSession",
        0x41 => "AcceptSession",
        0x43 => "ReplyAndReceive",
        0x45 => "CreateEvent",
        0x4b => "CreateCodeMemory",
        0x4c => "ControlCodeMemory",
        0x50 => "CreateSharedMemory",
        0x51 => "MapTransferMemory",
        0x52 => "UnmapTransferMemory",
        0x6f => "GetSystemInfo",
        0x73 => "SetProcessMemoryPermission",
        0x76 => "QueryProcessMemory",
        0x77 => "MapProcessCodeMemory",
        0x78 => "UnmapProcessCodeMemory",
        0x7f => "CallSecureMonitor",
        0x80 => "SetGpuMemoryAttribute",
        _ => return None,
    })
}

/// How many arguments are shown in the trace, as many as the call has.
const fn arguments(number: u16) -> usize {
    match number {
        0x07 | 0x0a | 0x10 | 0x1e | 0x36 => 0,
        0x01 | 0x09 | 0x0b | 0x0c | 0x11 | 0x12 | 0x16 | 0x17 | 0x19 | 0x1b | 0x1d | 0x24
        | 0x25 | 0x27 | 0x2c | 0x2d => 2,
        0x03 | 0x0e | 0x13 | 0x15 | 0x18 | 0x1c | 0x34 | 0x35 | 0x29 | 0x80 => 4,
        0x08 => 6,
        _ => 3,
    }
}

/// The largest message of `OutputDebugString` that is read.
const LONGEST_MESSAGE: u64 = 4096;
/// The core that means the process's own.
const PROCESS_CORE: i32 = -2;
/// The core that means none in particular.
const ANY_CORE: i32 = -1;
/// The core that means the one that is set.
const SAME_CORE: i32 = -3;

/// Up to three return registers (`X0..X2`), stored inline without heap allocation.
#[derive(Clone, Copy)]
pub struct ReturnValues {
    regs: [u64; 3],
    len: u8,
}

impl ReturnValues {
    #[inline]
    pub const fn one(x0: u64) -> Self {
        Self { regs: [x0, 0, 0], len: 1 }
    }

    #[inline]
    pub const fn two(x0: u64, x1: u64) -> Self {
        Self { regs: [x0, x1, 0], len: 2 }
    }

    #[inline]
    pub const fn three(x0: u64, x1: u64, x2: u64) -> Self {
        Self { regs: [x0, x1, x2], len: 3 }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u64] {
        &self.regs[..self.len as usize]
    }
}

pub type Values = Result<ReturnValues>;

impl Machine {
    /// Answers the system call of the thread that runs on `core`.
    pub fn system_call(&mut self, core: usize, id: ThreadId, number: u16) {
        let context = self.threads.get(id).context.as_ref().expect("it is off its core");
        let (x, pc) = (context.x, context.pc);
        let line = self.config.trace.is_some().then(|| {
            let shown: Vec<_> =
                x[..arguments(number)].iter().map(|value| format!("{value:#x}")).collect();
            let place = self.process.place(pc - 4);
            let name = name(number).map_or_else(|| format!("svc {number:#x}"), str::to_owned);
            format!("t{} {place} {name}({})", self.threads.get(id).number, shown.join(", "))
        });
        let outcome = self.answer(core, id, number, &x);
        if let Some(line) = line {
            let end = match &outcome {
                None => String::new(),
                Some(Ok(values)) => {
                    values.as_slice().iter().map(|value| format!(" {value:#x}")).collect()
                }
                Some(Err(error)) => format!(" error {:#x} ({})", error.0, error.description()),
            };
            self.log(&format!("{line} ={end}"));
        }
        // It may be gone, or in a queue by now. Its registers are there all the same.
        let context = self.threads.all.get_mut(id).and_then(|thread| thread.context.as_mut());
        match (outcome, context) {
            (Some(Ok(values)), Some(context)) => {
                let slice = values.as_slice();
                context.x[..slice.len()].copy_from_slice(slice);
            }
            (Some(Err(error)), Some(context)) => {
                context.x[0] = error.0.into();
                // The outputs that a call would have had are cleared.
                let outputs = match number {
                    0x01 | 0x06 | 0x08 | 0x0c | 0x15 | 0x18 | 0x1f | 0x24 | 0x25 | 0x29 | 0x30
                    | 0x31 | 0x37 | 0x4b | 0x50 | 0x6f | 0x76 => 1,
                    0x0e | 0x45 => 2,
                    _ => 0,
                };
                context.x[1..=outputs].fill(0);
            }
            _ => {}
        }
    }

    /// The registers from X0 on, an error, or nothing for a call that returns nothing.
    fn answer(&mut self, core: usize, id: ThreadId, number: u16, x: &[u64; 31]) -> Option<Values> {
        let word = |n: usize| x[n] as u32;
        let memory = &mut self.process.memory;
        let done = |result: Result<()>| Some(result.map(|()| ReturnValues::one(0)));
        let one = |result: Result<u64>| Some(result.map(|value| ReturnValues::two(0, value)));
        let now = self.config.clock.ticks();
        let caller = Caller { core, id, now };
        match number {
            0x01 => one(memory.set_heap_size(x[1]).map(|start| start.0)),
            0x02 => done(memory.set_permission(VAddr(x[0]), x[1], word(2))),
            0x03 => {
                let allowed = attribute::UNCACHED | attribute::PERMISSION_LOCKED;
                done(memory.set_attribute(VAddr(x[0]), x[1], word(2), word(3), allowed))
            }
            0x04 => done(memory.map_alias(VAddr(x[0]), VAddr(x[1]), x[2])),
            0x05 => done(memory.unmap_alias(VAddr(x[0]), VAddr(x[1]), x[2])),
            0x06 => {
                let info = memory.query(VAddr(x[2]));
                let written = memory.space.write(VAddr(x[0]), info);
                one(written.map(|()| 0).map_err(|_| INVALID_POINTER))
            }
            0x07 => {
                self.stop(Stopped::Exited);
                None
            }
            0x08 => one(self.create_thread(x, id).map(u64::from)),
            0x09 => done(self.start_thread(word(0), id)),
            0x0a => {
                if let Some(id) = self.threads.exit(core, now) {
                    self.object_is_ready(Waitable::Thread(id));
                    self.process.end_thread(&mut self.threads, id);
                }
                if self.threads.alive() == 0 {
                    self.stop(Stopped::Exited);
                }
                None
            }
            0x0b => {
                match x[0] as i64 {
                    0 => self.threads.give_way(core, now, Yield::Here),
                    // The second lets go of the core for any thread. It is done as the first here.
                    -1 | -2 => self.threads.give_way(core, now, Yield::Migrate),
                    time if time > 0 => {
                        // Rounded up: 32 nanoseconds are a tick.
                        let until = now.saturating_add((time as u64).div_ceil(32));
                        self.threads.wait(core, now, On::Time, Some(until));
                    }
                    _ => {}
                }
                None
            }
            0x0c => {
                let thread = self.process.thread(word(1), id);
                one(thread.map(|id| self.threads.get(id).priority as u64))
            }
            0x0d => done(self.set_thread_priority(word(0), id, word(1) as i32)),
            0x0e => Some(self.process.thread(word(2), id).map(|id| {
                let thread = self.threads.get(id);
                ReturnValues::three(0, u64::from(thread.ideal as u32), thread.cores)
            })),
            0x0f => done(self.set_thread_cores(word(0), id, word(1) as i32, x[2])),
            0x10 => Some(Ok(ReturnValues::one(core as u64))),
            0x11 => done(self.signal_handle(word(0))),
            0x12 => done(self.clear_handle(word(0))),
            0x13 => done(self.map_shared(word(0), VAddr(x[1]), x[2], Some(word(3)))),
            0x14 => done(self.map_shared(word(0), VAddr(x[1]), x[2], None)),
            0x15 => one(self.create_transfer(VAddr(x[1]), x[2], word(3)).map(u64::from)),
            0x16 => done(self.close_handle(word(0))),
            0x17 => done(self.reset_handle(word(0))),
            0x18 => self.wait_for_objects(caller, VAddr(x[1]), word(2), x[3] as i64).transpose(),
            0x19 => done(self.cancel_wait(word(0), id)),
            0x1a => self.arbitrate_lock(caller, word(0), VAddr(x[1]), word(2)).transpose(),
            0x1b => done(self.arbitrate_unlock(id, VAddr(x[0]))),
            0x1c => {
                let what = (VAddr(x[0]), VAddr(x[1]), word(2));
                self.wait_for_key(caller, what, x[3] as i64).transpose()
            }
            0x1d => {
                self.signal_key(VAddr(x[0]), word(1) as i32);
                None
            }
            0x1e => Some(Ok(ReturnValues::one(now))),
            0x1f => one(self.connect(VAddr(x[1])).map(u64::from)),
            0x21 => self.send(caller, word(0), None),
            0x22 => self.send(caller, word(2), Some((VAddr(x[0]), x[1]))),
            0x24 => {
                // A thread's handle does too.
                let known = self.process.is_process(word(1));
                let known = known.or_else(|_| self.process.thread(word(1), id).map(|_| ()));
                one(known.map(|()| crate::process::PROCESS_NUMBER))
            }
            0x25 => one(self.process.thread(word(1), id).map(|id| self.threads.get(id).number)),
            0x26 => done(self.break_(core, id, x)),
            0x27 => done(self.debug_string(VAddr(x[0]), x[1])),
            0x28 => {
                let code = word(0);
                if code != 0 {
                    let summary = format!("ReturnFromException ({code:#x})");
                    let dump = self.describe_break(core, id, &summary, None);
                    if self.config.trace.is_some() {
                        self.log(&dump);
                    } else {
                        eprintln!("{dump}");
                    }
                    self.stop(Stopped::Crashed(summary));
                }
                None
            }
            0x29 => {
                match self.process.info(&self.threads, (word(1), word(2), x[3]), (id, core, now)) {
                    Some(result) => one(result),
                    None => {
                        self.unknown(format!("GetInfo {} (handle {:#x}, {:#x})", x[1], x[2], x[3]));
                        Some(Err(INVALID_ENUM_VALUE))
                    }
                }
            }
            // The host's caches are coherent.
            0x2a | 0x2b => done(Ok(())),
            0x2c => done(memory.set_physical(VAddr(x[0]), x[1], true)),
            0x2d => done(memory.set_physical(VAddr(x[0]), x[1], false)),
            0x30 => one(self.resource_limit_limit(word(1), word(2))),
            0x31 => one(self.resource_limit_current(word(1), word(2))),
            0x32 => self.set_thread_activity(caller, word(0), word(1)),
            0x33 => done(self.get_thread_context3(VAddr(x[0]), word(1), id)),
            0x34 => {
                let what = (VAddr(x[0]), word(1), x[2]);
                self.wait_for_address(caller, what, x[3] as i64).transpose()
            }
            0x35 => {
                let (value, count) = (word(2) as i32, word(3) as i32);
                done(self.signal_address(VAddr(x[0]), word(1), value, count))
            }
            0x36 => {
                self.end_pin(core, id);
                None
            }
            0x37 => one(self.resource_limit_peak(word(1), word(2))),
            0x45 => {
                let pair = self.create_event_pair();
                Some(
                    pair.map(|(signals, waits)| {
                        ReturnValues::three(0, signals.into(), waits.into())
                    }),
                )
            }
            0x4b => one(self.create_code_memory(VAddr(x[1]), x[2]).map(u64::from)),
            0x4c => done(self.control_code_memory(word(0), word(1), VAddr(x[2]), x[3], word(4))),
            0x50 => one(self.create_shared(x[1], word(2), word(3)).map(u64::from)),
            0x51 => done(self.map_transfer(word(0), VAddr(x[1]), x[2], Some(word(3)))),
            0x52 => done(self.map_transfer(word(0), VAddr(x[1]), x[2], None)),
            0x6f => one(self.system_info(word(1), word(2), x[3])),
            0x73 => done(self.set_process_memory_permission(word(0), VAddr(x[1]), x[2], word(3))),
            0x76 => one(self.query_process_memory(VAddr(x[0]), word(2), VAddr(x[3]))),
            0x77 => done(self.map_process_code_memory(word(0), VAddr(x[1]), VAddr(x[2]), x[3])),
            0x78 => done(self.unmap_process_code_memory(word(0), VAddr(x[1]), VAddr(x[2]), x[3])),
            0x80 => done(memory.set_attribute(VAddr(x[0]), x[1], word(2), word(3), attribute::GPU)),
            _ => {
                let name = name(number).unwrap_or("no name is known");
                self.unknown(format!("system call {number:#x} ({name})"));
                Some(Err(NOT_IMPLEMENTED))
            }
        }
    }

    fn close_handle(&mut self, handle: u32) -> Result<()> {
        let target = self.process.handles.close(handle).ok_or(INVALID_HANDLE)?;
        self.forget(target);
        Ok(())
    }

    /// Frees what a handle was for, when nothing else has it.
    pub fn forget(&mut self, target: Target) {
        match target {
            Target::Thread(id) => self.process.forget_thread(&mut self.threads, id),
            Target::Event { event, .. } => self.forget_event(event, false),
            Target::Memory(memory) => self.forget_memory(memory, false),
            Target::Session(client) => self.forget_client(client),
            Target::Process | Target::Limits => {}
        }
    }

    fn check_priority(&self, priority: i32) -> Result<()> {
        let good = (0..64).contains(&priority)
            && self.process.capabilities.priorities >> priority & 1 == 1;
        check(good, INVALID_PRIORITY)
    }

    fn create_thread(&mut self, x: &[u64; 31], current: ThreadId) -> Result<u32> {
        let core = match x[5] as i32 {
            PROCESS_CORE => self.process.core as i32,
            core => core,
        };
        let core = fold(core).filter(|&core| self.process.capabilities.cores >> core & 1 == 1);
        let core = core.ok_or(INVALID_CORE)?;
        self.check_priority(x[4] as i32)?;
        let (entry, register, stack) = (x[1], x[2], x[3]);
        let (id, handle) = self.process.create_thread(
            &mut self.threads,
            entry,
            register,
            stack,
            x[4] as i32,
            core,
        )?;
        // It takes over how numbers are rounded, and the flags (upstream `KThread::CloneFpuStatus`).
        let parent = self.threads.get(current).context.as_ref().expect("it is off its core");
        let (fpcr, fpsr) = (parent.fpcr, parent.fpsr);
        let context = self.threads.get_mut(id).context.as_mut().expect("it does not run");
        (context.fpcr, context.fpsr) = (fpcr, fpsr);
        Ok(handle)
    }

    fn start_thread(&mut self, handle: u32, current: ThreadId) -> Result<()> {
        let id = self.process.thread(handle, current)?;
        check(self.threads.get(id).state == crate::threads::State::Created, INVALID_STATE)?;
        self.threads.make_ready(id, false);
        Ok(())
    }

    fn set_thread_priority(&mut self, handle: u32, current: ThreadId, priority: i32) -> Result<()> {
        self.check_priority(priority)?;
        let id = self.process.thread(handle, current)?;
        self.threads.set_priority(id, priority);
        Ok(())
    }

    fn set_thread_cores(
        &mut self,
        handle: u32,
        current: ThreadId,
        core: i32,
        cores: u64,
    ) -> Result<()> {
        let (core, cores) = if core == PROCESS_CORE {
            (self.process.core as i32, 1 << self.process.core)
        } else {
            check(cores & !self.process.capabilities.cores == 0, INVALID_CORE)?;
            check(cores != 0, INVALID_COMBINATION)?;
            // The two cores that are not run here become the first two.
            let cores = (cores | cores >> CORES) & ((1 << CORES) - 1);
            let core = if core < 0 { core } else { fold(core).ok_or(INVALID_CORE)? as i32 };
            check(core >= SAME_CORE, INVALID_CORE)?;
            (core, cores)
        };
        let id = self.process.thread(handle, current)?;
        let core = if core == SAME_CORE { self.threads.get(id).ideal } else { core };
        check(core == ANY_CORE || cores >> core & 1 == 1, INVALID_COMBINATION)?;
        self.threads.set_cores(id, core, cores);
        Ok(())
    }

    /// `Break`. The high bit says that it only tells something, as when a module is loaded.
    fn break_(&mut self, core: usize, id: ThreadId, x: &[u64; 31]) -> Result<()> {
        let reason = x[0] as u32;
        if reason & 0x8000_0000 == 0 {
            let name = match reason {
                0 => "panic",
                1 => "assertion",
                2 => "break",
                7 => "uncaught C++ exception",
                _ => "break of another kind",
            };
            // Four bytes are a result code.
            let code = (x[2] == 4).then(|| self.process.memory.space.read::<u32>(VAddr(x[1])));
            let code = code.and_then(std::result::Result::ok);
            let code_str = code.map_or_else(String::new, |code| format!(", result {code:#x}"));
            let summary = format!("{name} ({reason}, {:#x}, {:#x}{code_str})", x[1], x[2]);
            let dump = self.describe_break(core, id, &summary, Some((x[1], x[2])));
            if self.config.trace.is_some() {
                self.log(&dump);
            } else {
                eprintln!("{dump}");
            }
            let thread = self.threads.get(id);
            let number = thread.number;
            let (pc, link) =
                thread.context.as_ref().map_or((0, 0), |ctx| (ctx.pc.wrapping_sub(4), ctx.x[30]));
            let pc = self.place_with_pac(pc).unwrap_or_else(|| self.process.place(pc));
            let link = self.place_with_pac(link).unwrap_or_else(|| self.process.place(link));
            self.stop(Stopped::Crashed(format!(
                "{summary}, thread {number} at {pc}, called from {link}"
            )));
        }
        Ok(())
    }

    fn debug_string(&mut self, at: VAddr, size: u64) -> Result<()> {
        if size == 0 {
            return Ok(());
        }
        check(Memory::contains(at, size), INVALID_CURRENT_MEMORY)?;
        let mut text = vec![0; size.min(LONGEST_MESSAGE) as usize];
        self.process.memory.space.copy_out(at, &mut text).map_err(|_| INVALID_CURRENT_MEMORY)?;
        self.log(&format!("the game says: {}", String::from_utf8_lossy(&text).trim_end()));
        Ok(())
    }

    fn resource_limit_limit(&self, handle: u32, which: u32) -> Result<u64> {
        check(self.process.handles.get(handle) == Some(Target::Limits), INVALID_HANDLE)?;
        match which {
            0 => Ok(crate::memory::APPLICATION_POOL),
            1 => Ok(crate::process::MOST_THREADS as u64),
            2 => Ok(700),
            3 => Ok(200),
            4 => Ok(900),
            _ => Err(INVALID_ENUM_VALUE),
        }
    }

    fn resource_limit_current(&mut self, handle: u32, which: u32) -> Result<u64> {
        check(self.process.handles.get(handle) == Some(Target::Limits), INVALID_HANDLE)?;
        let current = match which {
            0 => self.process.memory.usage.total(),
            1 => self.threads.alive() as u64,
            2 => self.events.user_count() as u64,
            3 => self.memories.transfer_count() as u64,
            4 => self.sessions.client_count() as u64,
            _ => return Err(INVALID_ENUM_VALUE),
        };
        let peak = &mut self.process.peaks[which as usize];
        *peak = (*peak).max(current);
        Ok(current)
    }

    fn resource_limit_peak(&mut self, handle: u32, which: u32) -> Result<u64> {
        let current = self.resource_limit_current(handle, which)?;
        Ok(self.process.peaks[which as usize].max(current))
    }

    fn set_thread_activity(
        &mut self,
        caller: Caller,
        handle: u32,
        activity: u32,
    ) -> Option<Values> {
        let pause = match activity {
            0 => false,
            1 => true,
            _ => return Some(Err(INVALID_ENUM_VALUE)),
        };
        let id = match self.process.thread(handle, caller.id) {
            Ok(id) => id,
            Err(err) => return Some(Err(err)),
        };
        if id == caller.id {
            return Some(Err(BUSY));
        }
        match self.threads.set_activity(id, pause) {
            Ok(true) => {
                // Target thread is still checked out on another core: park caller until it returns.
                self.threads.wait(caller.core, caller.now, On::Pause(id), None);
                None
            }
            Ok(false) => Some(Ok(ReturnValues::one(0))),
            Err(err) => Some(Err(err)),
        }
    }

    fn get_thread_context3(&self, out: VAddr, handle: u32, current: ThreadId) -> Result<()> {
        let id = self.process.thread(handle, current)?;
        check(id != current, BUSY)?;
        let thread = self.threads.get(id);
        check(thread.paused, INVALID_STATE)?;
        let ctx = thread.context.as_ref().ok_or(INVALID_STATE)?;
        let mut raw = [0u8; 0x320];
        for (i, &reg) in ctx.x.iter().enumerate() {
            raw[i * 8..i * 8 + 8].copy_from_slice(&reg.to_le_bytes());
        }
        raw[0xf8..0x100].copy_from_slice(&ctx.sp.to_le_bytes());
        raw[0x100..0x108].copy_from_slice(&ctx.pc.to_le_bytes());
        raw[0x108..0x10c].copy_from_slice(&ctx.nzcv.to_le_bytes());
        for (i, &vec) in ctx.v.iter().enumerate() {
            raw[0x110 + i * 16..0x120 + i * 16].copy_from_slice(&vec.to_le_bytes());
        }
        raw[0x310..0x314].copy_from_slice(&ctx.fpcr.to_le_bytes());
        raw[0x314..0x318].copy_from_slice(&ctx.fpsr.to_le_bytes());
        raw[0x318..0x320].copy_from_slice(&ctx.tpidr_el0.to_le_bytes());
        self.process.memory.space.copy_in(out, &raw).map_err(|_| INVALID_POINTER)
    }

    fn system_info(&self, kind: u32, handle: u32, sub: u64) -> Result<u64> {
        check(kind <= 2, INVALID_ENUM_VALUE)?;
        check(handle == 0, INVALID_HANDLE)?;
        match kind {
            0 => {
                check(sub <= 3, INVALID_COMBINATION)?;
                Ok(if sub == 0 { crate::memory::TOTAL_APPLICATION_POOL } else { 0 })
            }
            1 => {
                check(sub <= 3, INVALID_COMBINATION)?;
                Ok(if sub == 0 { self.process.memory.usage.total() } else { 0 })
            }
            2 => match sub {
                0 => Ok(1),
                1 => Ok(8),
                _ => Err(INVALID_COMBINATION),
            },
            _ => Err(INVALID_ENUM_VALUE),
        }
    }

    fn set_process_memory_permission(
        &mut self,
        handle: u32,
        at: VAddr,
        size: u64,
        permission: u32,
    ) -> Result<()> {
        self.process.is_process(handle)?;
        self.process.memory.set_process_permission(at, size, permission)
    }

    fn query_process_memory(&self, out: VAddr, handle: u32, at: VAddr) -> Result<u64> {
        self.process.is_process(handle)?;
        let info = self.process.memory.query(at);
        self.process.memory.space.write(out, info).map(|()| 0).map_err(|_| INVALID_POINTER)
    }

    fn map_process_code_memory(
        &mut self,
        handle: u32,
        dst: VAddr,
        src: VAddr,
        size: u64,
    ) -> Result<()> {
        self.process.is_process(handle)?;
        self.process.memory.map_process_code(dst, src, size)
    }

    fn unmap_process_code_memory(
        &mut self,
        handle: u32,
        dst: VAddr,
        src: VAddr,
        size: u64,
    ) -> Result<()> {
        self.process.is_process(handle)?;
        self.process.memory.unmap_process_code(dst, src, size)
    }
}

/// The core that stands for one of the console's eight.
fn fold(core: i32) -> Option<usize> {
    let core = usize::try_from(core).ok()?;
    match core {
        0..CORES => Some(core),
        6 | 7 => Some(core - CORES),
        _ => None,
    }
}
