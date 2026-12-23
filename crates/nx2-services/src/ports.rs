//! The names under which services are registered.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use nx2_kernel::ipc::{KernelCalls, Outcome, Protocol, Reply, Request, Session};
use nx2_types::ResultCode;

use crate::framework::{Interface, Journal, Unanswered, open, results};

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

    /// Opens a service. One that exists on the console and is not written yet opens too.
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
        if let Some(name) = NOT_WRITTEN.iter().find(|n| **n == name) {
            journal.say(format!("{name} opened, and nothing answers it yet"));
            return Ok(Box::new(NotWritten { name, journal: journal.clone() }));
        }
        journal.say(format!("there is no service {name}"));
        Err(NOT_REGISTERED)
    }
}

/// Services that applications can ask for, and that are not written yet.
#[rustfmt::skip]
pub(crate) const NOT_WRITTEN: &[&str] = &[
    "aud:u", "audin:u", "audout:u", "audrec:u", "audren:u", "bcat:u", "bsd:u", "btm:u", "caps:su", "caps:u", "chat:u",
    "csrng", "ectx:aw", "fatal:u", "fsp-srv", "hid", "hidbus", "hwopus", "irs", "jit:u", "ldn:u", "mii:u", "mm:u",
    "mnpp:app", "nfc:mf:u", "nfc:user", "nfp:user", "ngc:u", "ngct:u", "npns:u", "nsd:u", "ntc", "nvdrv", "pctl", "pctl:a",
    "pctl:r", "pctl:s", "pdm:qry", "pl:u", "psm", "sfdnsres", "spl:", "ssl", "stpl:u", "vi:u",
];

/// A service of which only the name is known.
struct NotWritten {
    name: &'static str,
    journal: Journal,
}

impl Session for NotWritten {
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
        });
        Outcome::Reply(Reply::error(results::UNKNOWN_COMMAND))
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
