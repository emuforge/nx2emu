//! Events: what they are, and the system calls for them.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use nx2_types::Table;

use crate::bell::{Mail, Signaller};
use crate::handles::{CURRENT_PROCESS, Target};
use crate::ipc::{EventId, EventKind, Signal};
use crate::machine::Machine;
use crate::results::*;
use crate::threads::Waitable;

/// How many events the program can make (upstream `k_resource_limit.cpp`).
const MOST_EVENTS: usize = 900;

struct Event {
    /// What signals it from other threads has this too.
    signalled: Arc<AtomicBool>,
    /// A service has it, so it stays when no handle is left.
    kept: bool,
    /// Who hears of it when the program signals it.
    listeners: Vec<Box<dyn Fn() + Send + Sync>>,
}

/// All events.
pub struct Events {
    names: Table<EventKind>,
    all: HashMap<EventId, Event>,
    mail: Arc<Mail>,
}

impl Events {
    pub fn new(mail: Arc<Mail>) -> Self {
        Self { names: Table::default(), all: HashMap::new(), mail }
    }

    pub fn create(&mut self, kept: bool) -> EventId {
        let id = self.names.insert(EventKind);
        self.all.insert(id, Event { signalled: Arc::default(), kept, listeners: Vec::new() });
        id
    }

    /// Whether it is signalled. One that is gone is not.
    pub fn is_signalled(&self, id: EventId) -> bool {
        self.all.get(&id).is_some_and(|event| event.signalled.load(Ordering::Acquire))
    }

    /// For the developer.
    pub fn describe(&self, id: EventId) -> String {
        let Some(event) = self.all.get(&id) else { return "an event that is gone".into() };
        let whose = if event.kept { "a service's" } else { "the program's" };
        let signalled = if self.is_signalled(id) { ", signalled" } else { "" };
        format!("{whose} {id:?}{signalled}")
    }

    pub fn signaller(&self, id: EventId) -> Arc<dyn Signal> {
        let signalled = self.all.get(&id).map(|event| event.signalled.clone()).unwrap_or_default();
        Arc::new(Signaller { event: id, signalled, mail: self.mail.clone() })
    }

    pub fn listen(&mut self, id: EventId, f: Box<dyn Fn() + Send + Sync>) {
        if let Some(event) = self.all.get_mut(&id) {
            event.listeners.push(f);
        }
    }

    /// What was signalled from other threads since the last time.
    pub fn take_mail(&self) -> Vec<EventId> {
        self.mail.take()
    }

    pub fn mail(&self) -> &Arc<Mail> {
        &self.mail
    }

    /// How many user-created events exist now.
    pub fn user_count(&self) -> usize {
        self.all.values().filter(|event| !event.kept).count()
    }

    fn remove(&mut self, id: EventId) {
        self.names.remove(id);
        self.all.remove(&id);
    }
}

impl Machine {
    /// Lets those go on that wait for what was signalled from other threads.
    pub fn read_mail(&mut self) {
        for event in self.events.take_mail() {
            self.object_is_ready(Waitable::Event(event));
        }
    }

    pub fn signal_event(&mut self, id: EventId) {
        let Some(event) = self.events.all.get(&id) else { return };
        if !event.signalled.swap(true, Ordering::AcqRel) {
            self.object_is_ready(Waitable::Event(id));
        }
    }

    pub fn clear_event(&mut self, id: EventId) {
        // Those that wait have seen a signal that came before.
        self.read_mail();
        if let Some(event) = self.events.all.get(&id) {
            event.signalled.store(false, Ordering::Release);
        }
    }

    /// A handle for an event was closed, or its service let go of it.
    pub fn forget_event(&mut self, id: EventId, let_go: bool) {
        let Some(event) = self.events.all.get_mut(&id) else { return };
        event.kept &= !let_go;
        let handle = |writable| self.process.handles.any(Target::Event { event: id, writable });
        if !event.kept && !handle(false) && !handle(true) {
            self.events.remove(id);
        }
    }

    /// `CreateEvent`: handles for the end that signals and the end that waits.
    pub fn create_event_pair(&mut self) -> Result<(u32, u32)> {
        let made = self.events.all.values().filter(|event| !event.kept).count();
        check(made < MOST_EVENTS, LIMIT_REACHED)?;
        let event = self.events.create(false);
        let handles = &mut self.process.handles;
        let pair = handles.add(Target::Event { event, writable: true }).and_then(|signals| {
            let waits = handles.add(Target::Event { event, writable: false });
            Ok((signals, waits.inspect_err(|_| _ = handles.close(signals))?))
        });
        pair.inspect_err(|_| self.events.remove(event))
    }

    /// `SignalEvent`, for the end that signals.
    pub fn signal_handle(&mut self, handle: u32) -> Result<()> {
        let Some(Target::Event { event, writable: true }) = self.process.handles.get(handle) else {
            return Err(INVALID_HANDLE);
        };
        self.signal_event(event);
        // They can signal other events, which come as mail.
        self.events.all.get(&event).into_iter().flat_map(|its| &its.listeners).for_each(|f| f());
        self.read_mail();
        Ok(())
    }

    /// `ClearEvent`, for either end.
    pub fn clear_handle(&mut self, handle: u32) -> Result<()> {
        let Some(Target::Event { event, .. }) = self.process.handles.get(handle) else {
            return Err(INVALID_HANDLE);
        };
        self.clear_event(event);
        Ok(())
    }

    /// `ResetSignal`: clears what was signalled, for the end that waits and for the process.
    pub fn reset_handle(&mut self, handle: u32) -> Result<()> {
        match self.process.handles.get(handle) {
            Some(Target::Event { event, writable: false }) => {
                check(self.events.is_signalled(event), INVALID_STATE)?;
                self.clear_event(event);
                Ok(())
            }
            other if handle == CURRENT_PROCESS || other == Some(Target::Process) => {
                check(std::mem::take(&mut self.process.signalled), INVALID_STATE)
            }
            _ => Err(INVALID_HANDLE),
        }
    }
}
