//! The state that all cores share, and what a core does with it.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use nx2_cpu::{Cpu, Exit};
use nx2_types::VAddr;

use crate::bell::{Bell, Mail};
use crate::events::Events;
use crate::memories::Memories;
use crate::process::Process;
use crate::sessions::Sessions;
use crate::threads::{On, ThreadId, Threads};
use crate::{CORES, Config, Stopped};

struct KernelProf {
    c0_idle_us: AtomicU64,
    c0_idle_cnt: AtomicU64,
    c0_woke_empty: AtomicU64,
    c0_idle_obj_us: AtomicU64,
    c0_idle_addr_us: AtomicU64,
    c0_idle_time_us: AtomicU64,
    c0_idle_oth_us: AtomicU64,
    c0_lock_us: AtomicU64,
    c0_svc: AtomicU64,
    c0_svc_counts: [AtomicU64; 128],
    c0_s35_kind: [AtomicU64; 3],
    c0_preempt: AtomicU64,
    c0_w_time_us: AtomicU64,
    c0_w_time_cnt: AtomicU64,
    c0_w_obj_us: AtomicU64,
    c0_w_obj_cnt: AtomicU64,
    c0_w_lock_us: AtomicU64,
    c0_w_lock_cnt: AtomicU64,
    c0_w_key_us: AtomicU64,
    c0_w_key_cnt: AtomicU64,
    c0_w_addr_us: AtomicU64,
    c0_w_addr_cnt: AtomicU64,
    c0_w_ans_us: AtomicU64,
    c0_w_ans_cnt: AtomicU64,
    last_flush_ms: AtomicU64,
}

impl KernelProf {
    const fn new() -> Self {
        Self {
            c0_idle_us: AtomicU64::new(0),
            c0_idle_cnt: AtomicU64::new(0),
            c0_woke_empty: AtomicU64::new(0),
            c0_idle_obj_us: AtomicU64::new(0),
            c0_idle_addr_us: AtomicU64::new(0),
            c0_idle_time_us: AtomicU64::new(0),
            c0_idle_oth_us: AtomicU64::new(0),
            c0_lock_us: AtomicU64::new(0),
            c0_svc: AtomicU64::new(0),
            c0_svc_counts: [const { AtomicU64::new(0) }; 128],
            c0_s35_kind: [const { AtomicU64::new(0) }; 3],
            c0_preempt: AtomicU64::new(0),
            c0_w_time_us: AtomicU64::new(0),
            c0_w_time_cnt: AtomicU64::new(0),
            c0_w_obj_us: AtomicU64::new(0),
            c0_w_obj_cnt: AtomicU64::new(0),
            c0_w_lock_us: AtomicU64::new(0),
            c0_w_lock_cnt: AtomicU64::new(0),
            c0_w_key_us: AtomicU64::new(0),
            c0_w_key_cnt: AtomicU64::new(0),
            c0_w_addr_us: AtomicU64::new(0),
            c0_w_addr_cnt: AtomicU64::new(0),
            c0_w_ans_us: AtomicU64::new(0),
            c0_w_ans_cnt: AtomicU64::new(0),
            last_flush_ms: AtomicU64::new(0),
        }
    }
}

static KERNEL_PROF: KernelProf = KernelProf::new();
static KERNEL_PROF_ENABLED: OnceLock<bool> = OnceLock::new();
static KERNEL_PROF_START: OnceLock<Instant> = OnceLock::new();

#[inline]
pub(crate) fn profile_enabled() -> bool {
    *KERNEL_PROF_ENABLED.get_or_init(|| {
        std::env::var("NX2EMU_GPU_PROFILE")
            .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
    })
}

pub(crate) fn note_core0_wait_finished(on: &On, us: u64) {
    let (us_ctr, cnt_ctr) = match on {
        On::Time => (&KERNEL_PROF.c0_w_time_us, &KERNEL_PROF.c0_w_time_cnt),
        On::Objects(_) => (&KERNEL_PROF.c0_w_obj_us, &KERNEL_PROF.c0_w_obj_cnt),
        On::Lock { .. } => (&KERNEL_PROF.c0_w_lock_us, &KERNEL_PROF.c0_w_lock_cnt),
        On::Key { .. } => (&KERNEL_PROF.c0_w_key_us, &KERNEL_PROF.c0_w_key_cnt),
        On::Address(_) => (&KERNEL_PROF.c0_w_addr_us, &KERNEL_PROF.c0_w_addr_cnt),
        On::Answer(_) | On::Pause(_) => (&KERNEL_PROF.c0_w_ans_us, &KERNEL_PROF.c0_w_ans_cnt),
    };
    us_ctr.fetch_add(us, Ordering::Relaxed);
    cnt_ctr.fetch_add(1, Ordering::Relaxed);
}

fn maybe_flush_kernel_prof() {
    let start = KERNEL_PROF_START.get_or_init(Instant::now);
    let up_ms = start.elapsed().as_millis() as u64;
    let last = KERNEL_PROF.last_flush_ms.load(Ordering::Relaxed);
    if up_ms.saturating_sub(last) < 1000 {
        return;
    }
    if KERNEL_PROF
        .last_flush_ms
        .compare_exchange(last, up_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let epoch_ms =
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
    let take = |c: &AtomicU64| c.swap(0, Ordering::Relaxed);
    eprintln!(
        "[NX2_PROF epoch_ms={epoch_ms} up_ms={up_ms}] kernel \
         c0_idle_us={} c0_idle_cnt={} c0_woke_empty={} \
         c0_idle_obj_us={} c0_idle_addr_us={} c0_idle_time_us={} c0_idle_oth_us={} \
         c0_lock_us={} c0_svc={} c0_preempt={} \
         w_time_us={} w_time_cnt={} w_obj_us={} w_obj_cnt={} \
         w_lock_us={} w_lock_cnt={} w_key_us={} w_key_cnt={} \
         w_addr_us={} w_addr_cnt={} w_ans_us={} w_ans_cnt={}",
        take(&KERNEL_PROF.c0_idle_us),
        take(&KERNEL_PROF.c0_idle_cnt),
        take(&KERNEL_PROF.c0_woke_empty),
        take(&KERNEL_PROF.c0_idle_obj_us),
        take(&KERNEL_PROF.c0_idle_addr_us),
        take(&KERNEL_PROF.c0_idle_time_us),
        take(&KERNEL_PROF.c0_idle_oth_us),
        take(&KERNEL_PROF.c0_lock_us),
        take(&KERNEL_PROF.c0_svc),
        take(&KERNEL_PROF.c0_preempt),
        take(&KERNEL_PROF.c0_w_time_us),
        take(&KERNEL_PROF.c0_w_time_cnt),
        take(&KERNEL_PROF.c0_w_obj_us),
        take(&KERNEL_PROF.c0_w_obj_cnt),
        take(&KERNEL_PROF.c0_w_lock_us),
        take(&KERNEL_PROF.c0_w_lock_cnt),
        take(&KERNEL_PROF.c0_w_key_us),
        take(&KERNEL_PROF.c0_w_key_cnt),
        take(&KERNEL_PROF.c0_w_addr_us),
        take(&KERNEL_PROF.c0_w_addr_cnt),
        take(&KERNEL_PROF.c0_w_ans_us),
        take(&KERNEL_PROF.c0_w_ans_cnt),
    );
    let mut top_svcs = [(0u64, 0usize); 6];
    for (num, cell) in KERNEL_PROF.c0_svc_counts.iter().enumerate() {
        let v = cell.swap(0, Ordering::Relaxed);
        if v > top_svcs[5].0 {
            top_svcs[5] = (v, num);
            top_svcs.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        }
    }
    let mut svc_line = String::new();
    for &(cnt, num) in &top_svcs {
        if cnt != 0 {
            use std::fmt::Write as _;
            let _ = write!(svc_line, " s{num:02x}={cnt}");
        }
    }
    if !svc_line.is_empty() {
        let k0 = KERNEL_PROF.c0_s35_kind[0].swap(0, Ordering::Relaxed);
        let k1 = KERNEL_PROF.c0_s35_kind[1].swap(0, Ordering::Relaxed);
        let k2 = KERNEL_PROF.c0_s35_kind[2].swap(0, Ordering::Relaxed);
        eprintln!(
            "[NX2_PROF epoch_ms={epoch_ms} up_ms={up_ms}] svc_top{svc_line} s35k0={k0} s35k1={k1} s35k2={k2}"
        );
    }
}

/// How many instructions a core runs before it looks whether something else is due.
/// Event wakeups, priority changes, and thread pauses signal `halts[core]` immediately (checked
/// every `AT_ONCE = 65,536` instructions in `nx2-jit`), so a 400k quantum cuts global kernel-lock
/// contention 4x without delaying wakeups.
const BUDGET: u64 = 400_000;

/// Where a thread's storage says how often it asked not to be interrupted.
const DISABLE_COUNT: u64 = 0x100;
/// Where the kernel says that it held an interruption back.
const INTERRUPT_FLAG: u64 = 0x102;

/// Where the kernel says what a thread adds to the system counter to get the time that it ran.
const CPU_TIME: u64 = 0x108;

/// The process with its threads, under the kernel's lock.
pub struct Machine {
    pub config: Config,
    pub process: Process,
    pub threads: Threads,
    pub events: Events,
    pub memories: Memories,
    pub sessions: Sessions,
    pub stopped: Option<Stopped>,
    /// What was logged as unknown.
    unknown: HashSet<String>,
}

impl Machine {
    pub fn new(config: Config, process: Process, threads: Threads, mail: Arc<Mail>) -> Self {
        let events = Events::new(mail);
        let memories = Memories::new(config.memory.clone(), process.memory.holds.clone());
        let sessions = Sessions::default();
        Self {
            config,
            process,
            threads,
            events,
            memories,
            sessions,
            stopped: None,
            unknown: HashSet::new(),
        }
    }

    pub fn log(&mut self, line: &str) {
        if let Some(trace) = &mut self.config.trace {
            trace(line);
        }
    }

    /// Ends the machine. The first reason counts.
    pub fn stop(&mut self, why: Stopped) {
        self.stopped.get_or_insert(why);
        self.threads.halt_all();
    }

    /// Notes something that is not known, once, and stops when that is asked for.
    pub fn unknown(&mut self, what: String) {
        if self.config.strict {
            self.stop(Stopped::Unknown(what.clone()));
        }
        if self.unknown.insert(what.clone()) {
            let line = format!("not known: {what}");
            if self.config.trace.is_some() {
                self.log(&line);
            } else {
                eprintln!("{line}");
            }
        }
    }

    /// A thread that must not be interrupted now has a count in its storage. It keeps the core, and a flag there tells it to
    /// call `SynchronizePreemptionState` when it is done.
    fn interrupted(&mut self, core: usize, id: ThreadId) {
        let storage = self.threads.get(id).storage;
        let space = &self.process.memory.space;
        let busy = space.read::<u16>(storage.add(DISABLE_COUNT)).is_ok_and(|count| count != 0);
        if busy && self.threads.pin(core, self.config.clock.ticks()) {
            let _ = space.write(storage.add(INTERRUPT_FLAG), 1u16);
        }
    }

    /// `SynchronizePreemptionState`.
    pub fn end_pin(&mut self, core: usize, id: ThreadId) {
        if self.threads.unpin(core, id) {
            let flag = self.threads.get(id).storage.add(INTERRUPT_FLAG);
            let _ = self.process.memory.space.write(flag, 0u16);
        }
    }

    /// Tells a thread that just got the core how long it ran before (upstream `KThread::UpdateTlsThreadCpuTime`).
    fn tell_cpu_time(&self, id: ThreadId, now: u64) {
        let thread = self.threads.get(id);
        let value = thread.ticks.wrapping_sub(now);
        let _ = self.process.memory.space.write(thread.storage.add(CPU_TIME), value);
    }

    /// Does what a core came back for.
    fn handle(&mut self, core: usize, id: ThreadId, exit: Exit) {
        let context = self.threads.get(id).context.as_ref().expect("it is off its core");
        let (pc, link) = (context.pc, context.x[30]);
        let what = match exit {
            Exit::Svc(number) => return self.system_call(core, id, number),
            Exit::Preempted => return self.interrupted(core, id),
            Exit::MemoryFault(fault) => {
                let tagged = self.process.memory.space.tagged(fault);
                let hint =
                    tagged.map(|at| format!(" (mapped at {:#x} without its top byte)", at.0));
                let hint = hint.unwrap_or_default();
                format!("{:?} at {:#x}{hint}", fault.kind, fault.address.0)
            }
            Exit::Undefined(word) => format!("instruction {word:08x}"),
            Exit::Breakpoint(number) => format!("breakpoint {number:#x}"),
        };
        let (pc, link) = (self.process.place(pc), self.process.place(link));
        let number = self.threads.get(id).number;
        self.stop(Stopped::Crashed(format!("{what}, thread {number} at {pc}, called from {link}")));
    }
}

fn lock(machine: &Mutex<Machine>) -> MutexGuard<'_, Machine> {
    for _ in 0..16 {
        match machine.try_lock() {
            Ok(guard) => return guard,
            Err(std::sync::TryLockError::WouldBlock) => {
                for _ in 0..4 {
                    std::hint::spin_loop();
                }
            }
            Err(std::sync::TryLockError::Poisoned(_)) => {
                panic!("no panic under the kernel's lock")
            }
        }
    }
    machine.lock().expect("no panic under the kernel's lock")
}

/// Runs a core until the machine stops.
pub fn run_core(
    machine: &Mutex<Machine>,
    wake: &[Bell; CORES],
    core: usize,
    cpu: &mut dyn Cpu,
    stop: &AtomicBool,
) {
    nx2_types::affinity::pin_cpu_core(core);
    let prof_c0 = core == 0 && profile_enabled();
    let mut m = lock(machine);
    let clock = Arc::clone(&m.config.clock);
    let space = m.process.memory.space.clone();
    let halt = m.threads.halts[core].clone();
    let mail = Arc::clone(m.events.mail());
    let fast = Arc::clone(&m.threads.fast);
    let tracing = m.config.trace.is_some();
    let mut waited = false;
    let mut last_c0_id: Option<ThreadId> = None;
    while m.stopped.is_none() && !stop.load(Ordering::Relaxed) {
        m.read_mail();
        let now = clock.ticks();
        let Some(id) = m.threads.schedule(core, now) else {
            let idle_kind = if prof_c0 {
                if waited {
                    KERNEL_PROF.c0_woke_empty.fetch_add(1, Ordering::Relaxed);
                }
                match last_c0_id.and_then(|id| m.threads.try_get(id)).and_then(|t| t.on.as_ref()) {
                    Some(On::Objects(_)) => 1u8,
                    Some(On::Address(_)) => 2u8,
                    Some(On::Time) => 3u8,
                    _ => 0u8,
                }
            } else {
                0u8
            };
            let time = m.threads.begin_wait(core, now);
            drop(m);
            let t_idle = prof_c0.then(Instant::now);
            wake[core].wait(time);
            if let Some(t) = t_idle {
                let us = t.elapsed().as_micros() as u64;
                KERNEL_PROF.c0_idle_us.fetch_add(us, Ordering::Relaxed);
                KERNEL_PROF.c0_idle_cnt.fetch_add(1, Ordering::Relaxed);
                match idle_kind {
                    1 => KERNEL_PROF.c0_idle_obj_us.fetch_add(us, Ordering::Relaxed),
                    2 => KERNEL_PROF.c0_idle_addr_us.fetch_add(us, Ordering::Relaxed),
                    3 => KERNEL_PROF.c0_idle_time_us.fetch_add(us, Ordering::Relaxed),
                    _ => KERNEL_PROF.c0_idle_oth_us.fetch_add(us, Ordering::Relaxed),
                };
                maybe_flush_kernel_prof();
            }
            let t_lk = prof_c0.then(Instant::now);
            m = lock(machine);
            if let Some(t) = t_lk {
                KERNEL_PROF.c0_lock_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            let ticks = clock.ticks().saturating_sub(now);
            m.threads.end_wait(core, ticks);
            waited = true;
            continue;
        };
        if prof_c0 {
            last_c0_id = Some(id);
        }
        if std::mem::take(&mut waited) {
            m.threads.hand_over_watch();
        }
        if m.threads.turn(core, now) == 0 {
            m.tell_cpu_time(id, now);
        }
        let mut context = m.threads.get_mut(id).context.take().expect("nobody else runs it");
        drop(m);
        let mut exit = cpu.run(&mut context, BUDGET);
        let mut s35_wake_only = false;
        if !tracing {
            let mut fast_svcs = 0u32;
            while let Exit::Svc(number) = exit {
                let handled = match number {
                    0x0b => {
                        let time = context.x[0] as i64;
                        if time < -2 {
                            true
                        } else if time <= 0
                            && !mail.has_pending()
                            && !halt.is_requested()
                            && clock.ticks() < fast.next_deadline.load(Ordering::Relaxed)
                        {
                            let mask = fast.ready_mask.load(Ordering::Acquire);
                            let can_skip =
                                if time == 0 { (mask & (1u8 << core)) == 0 } else { mask == 0 };
                            if can_skip {
                                context.exclusive = None;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    0x10 => {
                        context.x[0] = core as u64;
                        true
                    }
                    0x1a => {
                        let handle = context.x[0] as u32;
                        let address = VAddr(context.x[1]);
                        if address.is_aligned(4)
                            && space
                                .read::<u32>(address)
                                .is_ok_and(|word| word != handle | (1u32 << 30))
                        {
                            context.x[0] = 0;
                            true
                        } else {
                            false
                        }
                    }
                    0x1e => {
                        context.x[0] = clock.ticks();
                        true
                    }
                    0x2a | 0x2b => {
                        context.x[0] = 0;
                        true
                    }
                    0x34 => {
                        let address = VAddr(context.x[0]);
                        let kind = context.x[1] as u32;
                        let value = context.x[2];
                        let word = value as i32;
                        let immediate_invalid = match kind {
                            0 | 1 if address.is_aligned(4) => space
                                .read::<u32>(address)
                                .is_ok_and(|old| old.cast_signed() >= word),
                            2 if address.is_aligned(4) => space
                                .read::<u32>(address)
                                .is_ok_and(|old| old.cast_signed() != word),
                            3 if address.is_aligned(8) => {
                                space.read::<u64>(address).is_ok_and(|old| old != value)
                            }
                            _ => false,
                        };
                        if immediate_invalid {
                            context.x[0] = crate::results::INVALID_STATE.0.into();
                            true
                        } else {
                            false
                        }
                    }
                    0x35 => {
                        let address = VAddr(context.x[0]);
                        let kind = context.x[1] as u32;
                        if address.is_aligned(4) {
                            if kind == 0 {
                                fence(Ordering::SeqCst);
                                if fast.addr_bucket(address.0).load(Ordering::SeqCst) == 0 {
                                    context.x[0] = 0;
                                    true
                                } else {
                                    false
                                }
                            } else if kind == 1 {
                                let value = context.x[2] as u32;
                                let next = value.wrapping_add(1);
                                match space.compare_exchange(address, value, next) {
                                    Ok(found) if found == value => {
                                        if fast.addr_bucket(address.0).load(Ordering::SeqCst) == 0 {
                                            context.x[0] = 0;
                                            true
                                        } else {
                                            s35_wake_only = true;
                                            false
                                        }
                                    }
                                    Ok(_) => {
                                        context.x[0] = crate::results::INVALID_STATE.0.into();
                                        true
                                    }
                                    Err(_) => false,
                                }
                            } else if kind == 2 {
                                let value = context.x[2] as u32 as i32;
                                if space
                                    .read::<u32>(address)
                                    .is_ok_and(|old| old.cast_signed() != value)
                                {
                                    context.x[0] = crate::results::INVALID_STATE.0.into();
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
                if !handled {
                    break;
                }
                if prof_c0 {
                    KERNEL_PROF.c0_svc.fetch_add(1, Ordering::Relaxed);
                }
                fast_svcs += 1;
                if fast_svcs >= 64 || stop.load(Ordering::Relaxed) {
                    exit = Exit::Preempted;
                    break;
                }
                exit = cpu.run(&mut context, BUDGET);
            }
        }
        let t_lk = prof_c0.then(Instant::now);
        m = lock(machine);
        if let Some(t) = t_lk {
            KERNEL_PROF.c0_lock_us.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            match exit {
                Exit::Svc(num) => {
                    KERNEL_PROF.c0_svc.fetch_add(1, Ordering::Relaxed);
                    if let Some(slot) = KERNEL_PROF.c0_svc_counts.get(num as usize) {
                        slot.fetch_add(1, Ordering::Relaxed);
                    }
                    if num == 0x35 {
                        let k = context.x[1] as usize;
                        if k < 3 {
                            KERNEL_PROF.c0_s35_kind[k].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                Exit::Preempted => {
                    KERNEL_PROF.c0_preempt.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
            maybe_flush_kernel_prof();
        }
        if s35_wake_only {
            let address = VAddr(context.x[0]);
            let count = context.x[3] as u32 as i32;
            context.x[0] = 0;
            m.threads.get_mut(id).context = Some(context);
            if m.threads.get_mut(id).paused {
                m.threads.wake_pause_waiters(id);
            }
            m.read_mail();
            let _ = m.signal_address(address, 0, 0, count);
            continue;
        }
        m.threads.get_mut(id).context = Some(context);
        if m.threads.get(id).paused {
            m.threads.wake_pause_waiters(id);
        }
        m.read_mail();
        m.handle(core, id, exit);
    }
    let now = m.config.clock.ticks();
    m.threads.pause(core, now);
}
