//! `sm:`, which opens the other services by their names.

use nx2_kernel::ipc::{Protocol, Reply};
use nx2_types::ResultCode;

use crate::framework::{Answer, Call, Command, Interface, done, fixed, named, real};
use crate::ports::Ports;

const INVALID_CLIENT: ResultCode = ResultCode::new(21, 2);
const INVALID_NAME: ResultCode = ResultCode::new(21, 6);

/// A connection to `sm:`.
pub struct ServiceManager {
    ports: Ports,
    initialized: bool,
}

impl ServiceManager {
    pub(crate) fn new(ports: Ports) -> Self {
        Self { ports, initialized: false }
    }

    fn initialize(&mut self, _: &mut Call<'_>) -> Answer {
        self.initialized = true;
        done()
    }

    fn get_service(&mut self, call: &mut Call<'_>) -> Answer {
        let result = (|| {
            if !self.initialized {
                return Err(INVALID_CLIENT);
            }
            let name = service_name(call.params().bytes(1)?)?;
            self.ports.open(&name, call.kernel, call.journal)
        })();
        match result {
            Ok(session) => Ok(Reply { sessions: vec![session], ..Reply::ok() }),
            Err(code) if call.request.protocol == Protocol::Tipc => {
                // TIPC GetService always includes a 1-handle move descriptor (null on error)
                // before the result word (upstream `SM::GetServiceTipc`).
                Ok(Reply { result: code, null_moves: 1, ..Reply::ok() })
            }
            Err(code) => Err(code.into()),
        }
    }
}

fn service_name(raw: [u8; 8]) -> Result<String, ResultCode> {
    let name: String =
        raw.iter().filter(|c| (b' '..=b'~').contains(c)).map(|c| char::from(*c)).collect();
    if name.is_empty() { Err(INVALID_NAME) } else { Ok(name) }
}

impl Interface for ServiceManager {
    const NAME: &'static str = "sm:";
    const CMIF: &'static [Command<Self>] = &[
        fixed(0, "Initialize", 0, 0, Self::initialize),
        real(1, "GetService", 8, 0, Self::get_service),
        named(2, "RegisterService"),
        named(3, "UnregisterService"),
        named(4, "DetachClient"),
    ];
    const TIPC: &'static [Command<Self>] = Self::CMIF;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{FakeKernel, Probe};

    fn manager() -> ServiceManager {
        ServiceManager::new(crate::test_console().ports)
    }

    #[test]
    fn a_service_opens_by_its_name_in_both_forms() {
        let kernel = &mut FakeKernel::new();
        for mut sm in [Probe::new(manager()), Probe::new(manager()).tipc()] {
            sm.fails(kernel, 1, b"set\0\0\0\0\0", INVALID_CLIENT);
            sm.gives(kernel, 0, &[], &[]);
            let reply = sm.call(kernel, 1, b"set\0\0\0\0\0");
            assert_eq!(reply.result, ResultCode::SUCCESS);
            assert_eq!(reply.sessions[0].name(), "set");
            assert!(reply.data.is_empty());
            sm.fails(kernel, 1, &[0; 8], INVALID_NAME);
            // Unknown services are auto-stubbed in normal mode (upstream `sm.cpp`).
            let stub = sm.call(kernel, 1, b"nothing!");
            assert_eq!(stub.result, ResultCode::SUCCESS);
            assert_eq!(stub.sessions[0].name(), "nx2:nothing!");
            sm.fails(kernel, 1, b"bsd:s\0\0\0", ResultCode::new(21, 8));
            sm.all_tried(kernel);
        }
        // Strict mode still refuses unknown services with NOT_REGISTERED.
        let strict_journal = crate::Journal::new(true);
        let mut strict_sm: Probe<ServiceManager> =
            Probe::over(crate::framework::open(manager(), &strict_journal), strict_journal);
        strict_sm.gives(kernel, 0, &[], &[]);
        strict_sm.fails(kernel, 1, b"nothing!", ResultCode::new(21, 7));
    }

    #[test]
    fn a_service_that_is_not_written_opens_and_auto_stubs() {
        let kernel = &mut FakeKernel::new();
        let mut sm = Probe::new(manager());
        sm.gives(kernel, 0, &[], &[]);
        let mut session = sm.call(kernel, 1, b"bcat:u\0\0").sessions.remove(0);
        assert_eq!(session.name(), "bcat:u");
        let request = nx2_kernel::ipc::Request {
            protocol: nx2_kernel::ipc::Protocol::Cmif,
            command: 3,
            data: &[],
            copied: &[],
            moved: &[],
            objects: &[],
            buffers: &[],
            pid: None,
        };
        for _ in 0..2 {
            let nx2_kernel::ipc::Outcome::Reply(reply) = session.request(&request, kernel) else {
                panic!("it waits")
            };
            assert_eq!(reply.result, ResultCode::SUCCESS);
            assert_eq!(reply.data.len(), crate::framework::STUB_ZEROED_BYTES);
            assert!(reply.data.iter().all(|&b| b == 0));
        }
        let lines = sm.journal.take_lines();
        assert_eq!(
            lines,
            ["bcat:u opened, and nothing answers it yet", "bcat:u 3: unknown is not answered"]
        );
    }
}
