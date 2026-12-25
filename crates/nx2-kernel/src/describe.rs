//! What the threads do, as text for the developer.

use std::fmt::Write;

use nx2_types::VAddr;

use crate::machine::Machine;
use crate::threads::{On, State, Thread, ThreadId, Waitable};

/// How many callers of a thread are listed.
const CALLERS: usize = 12;

impl Machine {
    /// A line for each thread that has not ended, and one with its callers.
    pub fn describe_threads(&self) -> String {
        let mut text = String::new();
        for (_, thread) in self.threads.all.iter().filter(|(_, it)| it.state != State::Exited) {
            let does = match (thread.state, &thread.on) {
                (State::Waiting, Some(on)) => self.describe_wait(on),
                (state, _) => format!("{state:?}"),
            };
            let Thread { number, priority, core, ticks, .. } = thread;
            let ms = ticks / (nx2_types::COUNTER_HZ / 1000);
            let _ =
                writeln!(text, "t{number} priority {priority} core {core}, ran {ms} ms: {does}");
            let _ = writeln!(text, "    {}", self.callers(thread).join(" < "));
        }
        text
    }

    fn describe_wait(&self, on: &On) -> String {
        let number = |id: ThreadId| self.threads.all.get(id).map_or(0, |thread| thread.number);
        match on {
            On::Time => "waits for its time".into(),
            On::Lock { owner, address, .. } => {
                format!("waits for the lock {address:#x} of t{}", number(*owner))
            }
            On::Key { key, address, .. } => {
                format!("waits for the condition variable {key:#x} with the lock {address:#x}")
            }
            On::Address(address) => format!("waits for the address {address:#x}"),
            On::Answer(_) => "waits for a service".into(),
            On::Pause(target) => format!("waits for t{} to pause", number(*target)),
            On::Objects(all) => {
                let name = |object: &Waitable| match object {
                    Waitable::Event(event) => self.events.describe(*event),
                    Waitable::Thread(id) => format!("the end of t{}", number(*id)),
                    Waitable::Process => "the process".into(),
                };
                format!("waits for {}", all.iter().map(name).collect::<Vec<_>>().join(", "))
            }
        }
    }

    /// Where a thread is, and who called it, from the chain of its frames.
    fn callers(&self, thread: &Thread) -> Vec<String> {
        let Some(context) = &thread.context else { return Vec::new() };
        let mut places = vec![context.pc, context.x[30]];
        let mut frame = context.x[29];
        while places.len() < CALLERS && frame != 0 && frame.is_multiple_of(8) {
            let read = |at| self.process.memory.space.read::<u64>(VAddr(at));
            let (Ok(next), Ok(link)) = (read(frame), read(frame.wrapping_add(8))) else { break };
            places.push(link);
            // The stack grows down.
            if next <= frame {
                break;
            }
            frame = next;
        }
        places.into_iter().filter(|&place| place != 0).map(|at| self.process.place(at)).collect()
    }
}
