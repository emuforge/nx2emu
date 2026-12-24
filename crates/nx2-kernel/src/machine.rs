//! The state that all cores share, and what a core does with it.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

use nx2_cpu::{Cpu, Exit};

use crate::bell::{Bell, Mail};
use crate::events::Events;
use crate::memories::Memories;
use crate::process::Process;
use crate::sessions::Sessions;
use crate::threads::{ThreadId, Threads};
use crate::{CORES, Config, Stopped};

/// How many instructions a core runs before it looks whether something else is due.
const BUDGET: u64 = 100_000;

/// `SleepThread`.
const SLEEP: u16 = 0x0b;
/// How often in a row a thread can give way without the kernel's lock. Somebody has to look for what is due.
const FREE_YIELDS: u32 = 64;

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

    /// Tells a thread that just got the core how long it ran before (Lichii, `KThread::UpdateTlsThreadCpuTime`).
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
    machine.lock().expect("no panic under the kernel's lock")
}

/// Gives the lock back, says whether all threads that are ready have a core, and wakes the cores that have something to do.
fn unlock(mut m: MutexGuard<'_, Machine>, wake: &[Bell; CORES], nobody_waits: &AtomicBool) {
    nobody_waits.store(m.threads.nobody_waits(), Relaxed);
    let rings = m.threads.take_rings();
    drop(m);
    rings.iter().zip(wake).filter(|(rings, _)| **rings).for_each(|(_, bell)| bell.ring());
}

/// Runs a core until the machine stops.
pub fn run_core(
    machine: &Mutex<Machine>,
    wake: &[Bell; CORES],
    core: usize,
    cpu: &mut dyn Cpu,
    stop: &AtomicBool,
    nobody_waits: &AtomicBool,
) {
    let mut m = lock(machine);
    let mut waited = false;
    while m.stopped.is_none() && !stop.load(Relaxed) {
        m.read_mail();
        let now = m.config.clock.ticks();
        let Some(id) = m.threads.schedule(core, now) else {
            let time = m.threads.begin_wait(core, now);
            unlock(m, wake, nobody_waits);
            wake[core].wait(time);
            m = lock(machine);
            let ticks = m.config.clock.ticks().saturating_sub(now);
            m.threads.end_wait(core, ticks);
            waited = true;
            continue;
        };
        if std::mem::take(&mut waited) {
            m.threads.hand_over_watch();
        }
        if m.threads.turn(core, now) == 0 {
            m.tell_cpu_time(id, now);
        }
        let mut context = m.threads.get_mut(id).context.take().expect("nobody else runs it");
        let traced = m.config.trace.is_some();
        unlock(m, wake, nobody_waits);
        let mut yields = 0;
        let exit = loop {
            let exit = cpu.run(&mut context, BUDGET);
            // Games wait for each other's threads like this, very often. With no thread to give way to, nothing happens.
            let yields_now = exit == Exit::Svc(SLEEP) && (-2..=0).contains(&(context.x[0] as i64));
            if !yields_now || traced || yields == FREE_YIELDS || !nobody_waits.load(Relaxed) {
                break exit;
            }
            context.exclusive = None;
            yields += 1;
        };
        m = lock(machine);
        m.threads.get_mut(id).context = Some(context);
        m.read_mail();
        m.handle(core, id, exit);
    }
    let now = m.config.clock.ticks();
    m.threads.pause(core, now);
    unlock(m, wake, nobody_waits);
}
