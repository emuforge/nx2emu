//! Threads of the host that do long work for services, such as reading files, without the kernel's lock.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};

use crate::ipc::{Reply, Signal, Work};

/// How much is done at once. More waits in a queue.
const WORKERS: usize = 3;

/// An answer that comes later. It is empty before that, and when the work panicked.
pub type Late = Arc<Mutex<Option<Reply>>>;

/// Work, where its answer goes, and what is signalled then.
struct Job {
    work: Work,
    late: Late,
    done: Done,
}

/// Signals at the end, also when the work panics: the thread that waits must hear of it.
struct Done(Arc<dyn Signal>);

impl Drop for Done {
    fn drop(&mut self) {
        self.0.signal();
    }
}

/// The threads. There are none before the first work, and they end with this.
#[derive(Default)]
pub struct Workers(Option<Sender<Job>>);

impl Workers {
    /// Gives work to the next free thread.
    pub fn start(&mut self, work: Work, signal: Arc<dyn Signal>) -> Late {
        let late = Late::default();
        let job = Job { work, late: late.clone(), done: Done(signal) };
        let jobs = self.0.get_or_insert_with(|| {
            let (send, jobs) = channel();
            let jobs = Arc::new(Mutex::new(jobs));
            for _ in 0..WORKERS {
                let jobs = jobs.clone();
                std::thread::spawn(move || run(&jobs));
            }
            send
        });
        // When no thread is left, the job is dropped, and that signals too.
        let _ = jobs.send(job);
        late
    }
}

fn run(jobs: &Mutex<Receiver<Job>>) {
    loop {
        let job = jobs.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok(Job { work, late, done }) = job else { return };
        let _done = done;
        let reply = work();
        *late.lock().unwrap_or_else(PoisonError::into_inner) = Some(reply);
    }
}
