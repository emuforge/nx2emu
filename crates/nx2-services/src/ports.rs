//! The names under which services are registered.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use nx2_kernel::ipc::{KernelCalls, Outcome, Protocol, Request, Session};
use nx2_types::ResultCode;

use crate::framework::{Interface, Journal, Unanswered, open};

const ALREADY_REGISTERED: ResultCode = ResultCode::new(21, 4);
const NOT_REGISTERED: ResultCode = ResultCode::new(21, 7);
const NOT_ALLOWED: ResultCode = ResultCode::new(21, 8);

type Opener = Box<dyn FnMut(&mut dyn KernelCalls, &Journal) -> Box<dyn Session> + Send>;

/// Services that are registered. A handle that is cheap to clone.
#[derive(Clone, Default)]
pub(crate) struct Ports(Arc<Mutex<BTreeMap<&'static str, Opener>>>);

impl Ports {
    /// Registers a service. `make` runs for each connection.
    pub fn register<T: Interface>(
        &self,
        name: &'static str,
        mut make: impl FnMut(&mut dyn KernelCalls) -> T + Send + 'static,
    ) -> Result<(), ResultCode> {
        let mut ports = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if ports.contains_key(name) {
            return Err(ALREADY_REGISTERED);
        }
        ports.insert(name, Box::new(move |kernel, journal| open(make(kernel), journal)));
        Ok(())
    }

    /// Opens a service. Unknown Switch 2 services are auto-stubbed in normal mode (Lichii `sm.cpp`).
    pub fn open(
        &self,
        name: &str,
        kernel: &mut dyn KernelCalls,
        journal: &Journal,
    ) -> Result<Box<dyn Session>, ResultCode> {
        // An application is given bsd:u. With bsd:s its sockets share one session, and a wait holds up all others.
        if matches!(name, "bsd:s" | "bsd:a") {
            return Err(NOT_ALLOWED);
        }
        let mut ports = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(opener) = ports.get_mut(name) {
            return Ok(opener(kernel, journal));
        }
        if let Some(known) = NOT_WRITTEN.iter().find(|n| **n == name) {
            journal.once(format!("{known} opened, and nothing answers it yet"));
            return Ok(Box::new(StubService { name: known, journal: journal.clone() }));
        }
        if journal.is_strict() {
            journal.say(format!("there is no service {name}"));
            return Err(NOT_REGISTERED);
        }
        let stub_name = intern_stub_name(name);
        journal.once(format!("Switch 2 service {name} does not exist, returning stub {stub_name}"));
        Ok(Box::new(StubService { name: stub_name, journal: journal.clone() }))
    }
}

/// Interns placeholder names for auto-stubbed Switch 2 services (Lichii `INx2StubInterface::InternName`).
fn intern_stub_name(name: &str) -> &'static str {
    const MAX_INTERNED: usize = 256;
    static NAMES: OnceLock<Mutex<Vec<&'static str>>> = OnceLock::new();
    let table = NAMES.get_or_init(Mutex::default);
    let mut guard = table.lock().unwrap_or_else(PoisonError::into_inner);
    let wanted = format!("nx2:{name}");
    if let Some(&existing) = guard.iter().find(|&&s| s == wanted) {
        return existing;
    }
    if guard.len() >= MAX_INTERNED {
        return "nx2:stub";
    }
    let leaked: &'static str = Box::leak(wanted.into_boxed_str());
    guard.push(leaked);
    leaked
}

/// Services that applications can ask for, and that are not written yet.
#[rustfmt::skip]
pub(crate) const NOT_WRITTEN: &[&str] = &[
    "audin:u", "audout:u", "audrec:u", "bcat:u", "btm:u", "caps:su", "caps:u", "chat:u",
    "csrng", "fatal:u", "hidbus", "irs", "jit:u", "ldn:u", "mii:u", "mm:u",
    "mnpp:app", "nfc:mf:u", "nfc:user", "ngc:u", "ngct:u", "npns:u", "nsd:u", "ntc", "nvdrv",
    "pdm:qry", "psm", "sfdnsres", "spl:", "ssl", "stpl:u", "vi:u",
];

/// A placeholder service whose commands are logged once and auto-stubbed (Lichii `INx2StubInterface`).
struct StubService {
    name: &'static str,
    journal: Journal,
}

impl Session for StubService {
    fn name(&self) -> &'static str {
        self.name
    }
    fn command_name(&self, _: Protocol, _: u32) -> Option<&'static str> {
        None
    }
    fn request(&mut self, request: &Request<'_>, _: &mut dyn KernelCalls) -> Outcome {
        self.journal.unanswered(Unanswered {
            interface: self.name,
            protocol: request.protocol,
            command: request.command,
            name: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_registered_once() {
        let ports = crate::test_console().ports;
        let again = ports.register("set", |_| crate::set::Settings::new(crate::Profile::default()));
        assert_eq!(again, Err(ALREADY_REGISTERED));
        let registered = ports.0.lock().expect("nothing panicked");
        assert!(NOT_WRITTEN.iter().all(|name| !registered.contains_key(name)));
    }
}
