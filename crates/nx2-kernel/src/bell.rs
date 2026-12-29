//! What a core without work waits for, and how other threads of the host tell the kernel of an event.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use nx2_cpu::Halt;

use crate::CORES;
use crate::ipc::{EventId, Signal};

/// Wakes one core. A ring before the wait counts too, so none is lost and nobody needs the kernel's lock to ring.
#[derive(Default)]
pub struct Bell {
    rung: AtomicBool,
    sleeping: AtomicBool,
    lock: Mutex<()>,
    changed: Condvar,
}

impl Bell {
    #[inline]
    pub fn ring(&self) {
        self.rung.store(true, Ordering::SeqCst);
        if self.sleeping.load(Ordering::SeqCst) {
            let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            self.changed.notify_one();
        }
    }

    /// Whether there was a ring since the last wait.
    #[cfg(test)]
    pub fn rung(&self) -> bool {
        self.rung.load(Ordering::Acquire)
    }

    /// Waits for a ring, and takes it.
    pub fn wait(&self, time: Duration) {
        if self.rung.load(Ordering::Relaxed) && self.rung.swap(false, Ordering::AcqRel) {
            return;
        }
        if time.is_zero() {
            return;
        }
        let guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.sleeping.store(true, Ordering::SeqCst);
        if !self.rung.swap(false, Ordering::SeqCst) {
            let _guard =
                self.changed.wait_timeout(guard, time).unwrap_or_else(PoisonError::into_inner).0;
            self.sleeping.store(false, Ordering::Release);
            self.rung.store(false, Ordering::Release);
        } else {
            self.sleeping.store(false, Ordering::Release);
        }
    }
}

/// One bell for each core.
pub type Bells = Arc<[Bell; CORES]>;

/// Events that were signalled from outside of the kernel's lock, until a core sees to them.
pub struct Mail {
    events: Mutex<Vec<EventId>>,
    any: AtomicBool,
    bells: Bells,
    /// What brings the cores back from the program.
    pub halts: OnceLock<Vec<Halt>>,
}

impl Mail {
    pub fn new(bells: Bells) -> Self {
        Self {
            events: Mutex::default(),
            any: AtomicBool::new(false),
            bells,
            halts: OnceLock::new(),
        }
    }

    fn post(&self, event: EventId) {
        self.events.lock().unwrap_or_else(PoisonError::into_inner).push(event);
        self.any.store(true, Ordering::Release);
        // One core is enough, whether it runs or waits: both requests stay until it has seen them.
        if let Some(halts) = self.halts.get() {
            halts[0].request();
        }
        self.bells[0].ring();
    }

    /// Whether any event is waiting to be delivered.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.any.load(Ordering::Acquire)
    }

    /// Takes what came.
    pub fn take(&self) -> Vec<EventId> {
        if !self.any.swap(false, Ordering::AcqRel) {
            return Vec::new();
        }
        std::mem::take(&mut *self.events.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// Signals one event from any thread.
pub struct Signaller {
    pub event: EventId,
    /// The event's state. The kernel has the other end.
    pub signalled: Arc<AtomicBool>,
    pub mail: Arc<Mail>,
}

impl Signal for Signaller {
    fn signal(&self) {
        if !self.signalled.swap(true, Ordering::AcqRel) {
            self.mail.post(self.event);
        }
    }
}
