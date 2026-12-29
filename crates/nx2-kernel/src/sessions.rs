//! Sessions: requests go from a thread's message to a service, and the answers back.

use std::collections::HashMap;
use std::sync::PoisonError;

use nx2_types::{Id, ResultCode, Table, VAddr};

use crate::handles::{CURRENT_PROCESS, Target};
use crate::ipc::{
    Buffer, Direction, EventId, Give, KernelCalls, MemoryId, Object, Outcome, Protocol, Reply,
    Request, Services, Session, Signal,
};
use crate::machine::Machine;
use crate::message::{self, Answer, Kind, Message};
use crate::process::PROCESS_NUMBER;
use crate::results::*;
use crate::threads::{On, ThreadId};
use crate::waits::Caller;
use crate::work::{Late, Workers};
use crate::{Stopped, memories};

/// How long a port's name can be, with the 0 at its end.
const LONGEST_NAME: u64 = 12;
/// What a session says that it takes through pointers (upstream `k_process.h`).
const POINTER_BUFFER: u16 = 0x8000;
/// The object is not in the domain. The number is from public descriptions, and the upstream reference stops there.
const NO_OBJECT: ResultCode = ResultCode::new(10, 261);

/// What a service gave: one object, or a domain of several. Copies of a session have it together.
pub struct Connection {
    domain: bool,
    objects: Vec<Option<Box<dyn Session>>>,
}

/// One end of a session. It has nothing when it was closed by a message and still has its handle.
pub struct Client(Option<Id<Connection>>);
pub type ClientId = Id<Client>;

#[derive(Default)]
pub struct Sessions {
    clients: Table<Client>,
    connections: Table<Connection>,
    workers: Workers,
    /// What the threads wait for that asked for something long.
    late: HashMap<ThreadId, Waiting>,
}

impl Sessions {
    /// How many client sessions are currently open.
    pub fn client_count(&self) -> usize {
        self.clients.iter().filter(|(_, client)| client.0.is_some()).count()
    }
}

/// A request that is answered later.
struct Waiting {
    connection: Id<Connection>,
    message: Message,
    event: EventId,
    reply: Late,
}

/// What came of a request.
enum Asked {
    Answer(Answer),
    /// It comes with this event.
    Later(EventId, Late),
    /// The thread waits and asks again, or the machine stops.
    Nothing,
}

/// Is in the place of the services while they are asked.
struct Busy;
impl Services for Busy {
    fn connect(
        &mut self,
        _port: &str,
        _kernel: &mut dyn KernelCalls,
    ) -> std::result::Result<Box<dyn Session>, ResultCode> {
        Err(NOT_FOUND)
    }
}

impl Machine {
    /// A handle for a new session.
    fn open(&mut self, session: Box<dyn Session>) -> Result<u32> {
        let connection = Connection { domain: false, objects: vec![Some(session)] };
        let connection = self.sessions.connections.insert(connection);
        self.open_client(connection)
    }

    fn open_client(&mut self, connection: Id<Connection>) -> Result<u32> {
        let client = self.sessions.clients.insert(Client(Some(connection)));
        let handle = self.process.handles.add(Target::Session(client));
        if handle.is_err() {
            self.forget_client(client);
        }
        handle
    }

    /// The handle of a session was closed.
    pub fn forget_client(&mut self, id: ClientId) {
        self.close_client(id);
        self.sessions.clients.remove(id);
    }

    /// Closes a session. Its objects are closed when no copy of it is left.
    fn close_client(&mut self, id: ClientId) {
        let client = self.sessions.clients.get_mut(id);
        let Some(connection) = client.and_then(|client| client.0.take()) else { return };
        if self.sessions.clients.iter().any(|(_, other)| other.0 == Some(connection)) {
            return;
        }
        let Some(gone) = self.sessions.connections.remove(connection) else { return };
        for mut object in gone.objects.into_iter().flatten() {
            object.close(self);
        }
    }

    /// `ConnectToNamedPort`.
    pub fn connect(&mut self, name: VAddr) -> Result<u32> {
        let mut bytes = Vec::new();
        loop {
            check((bytes.len() as u64) < LONGEST_NAME, OUT_OF_RANGE)?;
            let at = name.add(bytes.len() as u64);
            match self.process.memory.space.read::<u8>(at).map_err(|_| INVALID_POINTER)? {
                0 => break,
                byte => bytes.push(byte),
            }
        }
        let mut services = std::mem::replace(&mut self.config.services, Box::new(Busy));
        let session = services.connect(&String::from_utf8_lossy(&bytes), self);
        self.config.services = services;
        self.open(session?)
    }

    /// `SendSyncRequest`, for a message in the thread's storage or in a buffer of the program's.
    pub fn send(
        &mut self,
        caller: Caller,
        handle: u32,
        buffer: Option<(VAddr, u64)>,
    ) -> Option<crate::svc::Values> {
        match self.answer_message(caller, handle, buffer) {
            Ok(None) => None,
            Ok(Some(())) => Some(Ok(crate::svc::ReturnValues::one(0))),
            Err(error) => Some(Err(error)),
        }
    }

    /// Nothing when there is no answer now.
    fn answer_message(
        &mut self,
        caller: Caller,
        handle: u32,
        buffer: Option<(VAddr, u64)>,
    ) -> Result<Option<()>> {
        let (at, size) =
            buffer.unwrap_or((self.threads.get(caller.id).storage, message::SIZE as u64));
        if buffer.is_some() {
            check(at.is_aligned(nx2_types::PAGE_SIZE), INVALID_ADDRESS)?;
            check(size > 0 && size.is_multiple_of(nx2_types::PAGE_SIZE), INVALID_SIZE)?;
        }
        let (message, answer) = match self.sessions.late.remove(&caller.id) {
            Some(waiting) => {
                let answer = self.late_answer(&waiting);
                (waiting.message, answer)
            }
            None => match self.ask(caller, handle, (at, size))? {
                Some(answered) => answered,
                None => return Ok(None),
            },
        };
        let written = message::write(&message, &answer);
        check(written.len() as u64 * 4 <= size, INVALID_SIZE)?;
        let space = &self.process.memory.space;
        space.copy_in(at, bytemuck::cast_slice(&written)).map_err(|_| INVALID_CURRENT_MEMORY)?;
        for &handle in &message.moved {
            // It is the service's now.
            if let Some(target) = self.process.handles.close(handle) {
                self.forget(target);
            }
        }
        Ok(Some(()))
    }

    /// Reads a message, and asks for its answer. Nothing when there is none now.
    fn ask(
        &mut self,
        caller: Caller,
        handle: u32,
        (at, size): (VAddr, u64),
    ) -> Result<Option<(Message, Answer)>> {
        let Some(Target::Session(client)) = self.process.handles.get(handle) else {
            return Err(INVALID_HANDLE);
        };
        let connection = self.sessions.clients.get(client).and_then(|client| client.0);
        let connection = connection.ok_or(SESSION_CLOSED)?;
        let domain = self.sessions.connections.get(connection).is_some_and(|c| c.domain);
        // No message is longer than a page: its data has at most 1023 words, and it has at most 45 buffers.
        let mut words = vec![0u32; size.min(0x1800) as usize / 4];
        let space = &self.process.memory.space;
        space
            .copy_out(at, bytemuck::cast_slice_mut(&mut words))
            .map_err(|_| INVALID_CURRENT_MEMORY)?;
        let Some(mut message) = message::read(&words, domain) else {
            self.unknown(format!("message with the words {:x?}", &words[..4]));
            return Err(INVALID_COMBINATION);
        };
        if let Some((offset, len)) = message.inline_receive {
            message.buffers.push(Buffer {
                address: at.add(offset as u64),
                size: len as u64,
                direction: Direction::Out,
                pointer: true,
            });
        }
        let answer = match message.kind {
            Kind::Close => {
                self.close_client(client);
                return Err(SESSION_CLOSED);
            }
            Kind::Control => self.control(connection, &message),
            Kind::Request => match self.request(caller, connection, &message) {
                Asked::Answer(answer) => answer,
                Asked::Later(event, reply) => {
                    let waiting = Waiting { connection, message, event, reply };
                    self.sessions.late.insert(caller.id, waiting);
                    return Ok(None);
                }
                Asked::Nothing => return Ok(None),
            },
        };
        Ok(Some((message, answer)))
    }

    /// The answer that a thread waited for.
    fn late_answer(&mut self, waiting: &Waiting) -> Answer {
        self.forget_event(waiting.event, true);
        let reply = waiting.reply.lock().unwrap_or_else(PoisonError::into_inner).take();
        let Some(reply) = reply else {
            self.stop(Stopped::Crashed("the work for a service's answer panicked".into()));
            return Answer::default();
        };
        let in_domain = waiting.message.object.is_some();
        self.give(waiting.connection, in_domain, reply).unwrap_or_else(|code| Answer {
            result: code.0,
            objects: in_domain.then(Vec::new),
            ..Answer::default()
        })
    }

    /// A message for the session itself.
    fn control(&mut self, id: Id<Connection>, message: &Message) -> Answer {
        let data = |data: &[u8]| Answer { data: data.to_vec(), ..Answer::default() };
        match message.command {
            0 => {
                if let Some(connection) = self.sessions.connections.get_mut(id) {
                    connection.domain = true;
                }
                // Its one object has the number 1.
                data(&1u32.to_le_bytes())
            }
            1 => {
                // ConvertDomainToSession / CopyFromCurrentDomain: take an object out of the domain into its own session.
                let object_id = message
                    .data
                    .get(..4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .unwrap_or(1);
                let place = (object_id as usize).wrapping_sub(1);
                let extracted = self
                    .sessions
                    .connections
                    .get_mut(id)
                    .and_then(|c| c.objects.get_mut(place))
                    .and_then(Option::take);
                match extracted {
                    Some(session) => match self.open(session) {
                        Ok(handle) => Answer { moved: vec![handle], ..Answer::default() },
                        Err(error) => Answer { result: error.0, ..Answer::default() },
                    },
                    None => Answer { result: NO_OBJECT.0, ..Answer::default() },
                }
            }
            2 | 4 => match self.open_client(id) {
                Ok(handle) => Answer { moved: vec![handle], ..Answer::default() },
                Err(error) => Answer { result: error.0, ..Answer::default() },
            },
            3 => data(&POINTER_BUFFER.to_le_bytes()),
            command => {
                self.unknown(format!("control message {command} of a session"));
                Answer { result: NOT_IMPLEMENTED.0, ..Answer::default() }
            }
        }
    }

    /// What a handle in a message is for.
    fn object(&self, handle: u32) -> Object {
        match self.process.handles.get(handle) {
            _ if handle == CURRENT_PROCESS => Object::Process,
            Some(Target::Process) => Object::Process,
            Some(Target::Event { event, writable }) => Object::Event { event, writable },
            Some(Target::Memory(memory)) => Object::Memory(memory),
            Some(Target::Session(client)) => {
                let connection = self.sessions.clients.get(client).and_then(|client| client.0);
                connection.map_or(Object::Other(handle), |id| self.member(id, 1))
            }
            _ => Object::Other(handle),
        }
    }

    /// An object of a session, by its number.
    fn member(&self, id: Id<Connection>, number: u32) -> Object {
        let connection = self.sessions.connections.get(id);
        let place = (number as usize).wrapping_sub(1);
        match connection.and_then(|connection| connection.objects.get(place)) {
            Some(Some(session)) => Object::Session(session.token()),
            _ => Object::Other(number),
        }
    }

    /// Asks the service.
    fn request(&mut self, caller: Caller, id: Id<Connection>, message: &Message) -> Asked {
        let in_domain = message.object.is_some();
        let error = |code: ResultCode| Answer {
            result: code.0,
            objects: in_domain.then(Vec::new),
            ..Answer::default()
        };
        let number = match message.object {
            None => 1,
            Some(message::Object::Request(object) | message::Object::Close(object)) => object,
        };
        let place = (number as usize).wrapping_sub(1);
        let copied: Vec<_> = message.copied.iter().map(|&handle| self.object(handle)).collect();
        let moved: Vec<_> = message.moved.iter().map(|&handle| self.object(handle)).collect();
        let objects: Vec<_> = message.objects.iter().map(|&n| self.member(id, n)).collect();
        let connection = self.sessions.connections.get_mut(id);
        let object = connection.and_then(|it| it.objects.get_mut(place)).and_then(Option::take);
        let Some(mut session) = object else {
            self.unknown(format!("object {number}, which is not in the domain"));
            return Asked::Answer(error(NO_OBJECT));
        };
        if let Some(message::Object::Close(_)) = message.object {
            session.close(self);
            return Asked::Answer(error(ResultCode(0)));
        }
        let request = Request {
            protocol: message.protocol,
            command: message.command,
            data: &message.data,
            copied: &copied,
            moved: &moved,
            objects: &objects,
            buffers: &message.buffers,
            pid: message.pid.then_some(PROCESS_NUMBER),
        };
        let outcome = session.request(&request, self);
        self.log_request(caller, &*session, message, &outcome);
        if let Some(connection) = self.sessions.connections.get_mut(id) {
            connection.objects[place] = Some(session);
        }
        match outcome {
            Outcome::Reply(reply) => {
                Asked::Answer(self.give(id, in_domain, reply).unwrap_or_else(error))
            }
            Outcome::Pending(event) => {
                self.call_again(caller, event);
                Asked::Nothing
            }
            Outcome::Later(work) => {
                let event = self.events.create(true);
                let reply = self.sessions.workers.start(work, self.events.signaller(event));
                self.call_again(caller, event);
                Asked::Later(event, reply)
            }
            Outcome::Stop(why) => {
                self.stop(Stopped::Unknown(why));
                Asked::Nothing
            }
        }
    }

    /// Lets a thread make its call again when an event is signalled.
    fn call_again(&mut self, caller: Caller, event: EventId) {
        let context = self.threads.get_mut(caller.id).context.as_mut();
        context.expect("it is off its core").pc -= 4;
        if !self.events.is_signalled(event) {
            self.threads.wait(caller.core, caller.now, On::Answer(event), None);
        }
    }

    fn log_request(
        &mut self,
        caller: Caller,
        session: &dyn Session,
        message: &Message,
        outcome: &Outcome,
    ) {
        if self.config.trace.is_none() {
            return;
        }
        let form = if message.protocol == Protocol::Tipc { "tipc" } else { "cmif" };
        let name = session.command_name(message.protocol, message.command).unwrap_or("unknown");
        let end = match outcome {
            Outcome::Reply(reply) => format!("{:#x}", reply.result.0),
            Outcome::Pending(_) => "it waits".into(),
            Outcome::Later(_) => "it comes later".into(),
            Outcome::Stop(_) => "nothing answers it".into(),
        };
        let thread = self.threads.get(caller.id).number;
        let (service, command) = (session.name(), message.command);
        self.log(&format!("t{thread} {form} {service} {command} {name} = {end}"));
    }

    /// Makes handles and objects of what a service gave.
    fn give(&mut self, id: Id<Connection>, in_domain: bool, reply: Reply) -> Result<Answer> {
        let mut answer = Answer { result: reply.result.0, data: reply.data, ..Answer::default() };
        for copy in reply.copies {
            answer.copied.push(match copy {
                Give::Event(event) => {
                    self.process.handles.add(Target::Event { event, writable: false })?
                }
                Give::WritableEvent(event) => {
                    self.process.handles.add(Target::Event { event, writable: true })?
                }
                Give::Memory(memory) => self.process.handles.add(Target::Memory(memory))?,
                Give::Session(session) => self.open(session)?,
            });
        }
        if in_domain {
            let connection = self.sessions.connections.get_mut(id).ok_or(SESSION_CLOSED)?;
            let first = connection.objects.len() as u32 + 1;
            answer.objects = Some((first..).take(reply.sessions.len()).collect());
            connection.objects.extend(reply.sessions.into_iter().map(Some));
        } else {
            for session in reply.sessions {
                answer.moved.push(self.open(session)?);
            }
            answer.moved.extend(std::iter::repeat_n(0, reply.null_moves));
        }
        Ok(answer)
    }
}

impl KernelCalls for Machine {
    fn memory(&self) -> &nx2_mem::AddressSpace {
        &self.process.memory.space
    }
    fn clock(&self) -> &std::sync::Arc<dyn nx2_types::Clock> {
        &self.config.clock
    }
    fn create_event(&mut self) -> EventId {
        self.events.create(true)
    }
    fn signaller(&self, event: EventId) -> std::sync::Arc<dyn Signal> {
        self.events.signaller(event)
    }
    fn signal(&mut self, event: EventId) {
        self.signal_event(event);
    }
    fn clear(&mut self, event: EventId) {
        self.clear_event(event);
    }
    fn is_signalled(&self, event: EventId) -> bool {
        self.events.is_signalled(event)
    }
    fn on_signalled(&mut self, event: EventId, f: Box<dyn Fn() + Send + Sync>) {
        self.events.listen(event, f);
    }
    fn close_event(&mut self, event: EventId) {
        self.forget_event(event, true);
    }
    fn create_shared_memory(
        &mut self,
        size: u64,
        caller_writes: bool,
    ) -> std::result::Result<MemoryId, ResultCode> {
        self.new_shared_memory(size, caller_writes)
    }
    fn memory_pieces(&self, memory: MemoryId) -> memories::Pieces {
        self.memories.pieces(memory)
    }
    fn allocate_system(&mut self, size: u64) -> std::result::Result<memories::Pieces, ResultCode> {
        self.memories.take(size)
    }
    fn free_system(&mut self, pieces: &[(nx2_types::PAddr, u64)]) {
        self.memories.give_back(pieces);
    }
    fn system_memory(&self) -> std::sync::Arc<dyn crate::ipc::SystemMemory> {
        self.memories.system()
    }
    fn hold_pages(&mut self, pieces: &[(nx2_types::PAddr, u64)]) -> Box<dyn Send + Sync> {
        self.process.memory.holds.hold(pieces)
    }
    fn keep_memory(&mut self, memory: MemoryId) {
        self.memories.keep(memory);
    }
    fn release_memory(&mut self, memory: MemoryId) {
        self.forget_memory(memory, true);
    }
    fn exit_process(&mut self) {
        self.stop(Stopped::Exited);
    }
    fn map_code_memory(
        &mut self,
        src: VAddr,
        size: u64,
        bss: Option<(VAddr, u64)>,
    ) -> std::result::Result<VAddr, ResultCode> {
        let total = size.checked_add(bss.map_or(0, |(_, s)| s)).ok_or(INVALID_SIZE)?;
        let base = self.process.memory.place_aslr(total)?;
        self.process.memory.map_process_code(base, src, size)?;
        if let Some((bss_src, bss_size)) = bss
            && bss_size > 0
            && let Err(err) =
                self.process.memory.map_process_code(base.add(size), bss_src, bss_size)
        {
            let _ = self.process.memory.unmap_process_code(base, src, size);
            return Err(err);
        }
        Ok(base)
    }
    fn protect_code_memory(
        &mut self,
        base: VAddr,
        rx_size: u64,
        ro_size: u64,
        rw_size: u64,
    ) -> std::result::Result<(), ResultCode> {
        if rx_size > 0 {
            self.process.memory.set_process_permission(base, rx_size, 5)?;
        }
        if ro_size > 0 {
            self.process.memory.set_process_permission(base.add(rx_size), ro_size, 1)?;
        }
        if rw_size > 0 {
            self.process.memory.set_process_permission(base.add(rx_size + ro_size), rw_size, 3)?;
        }
        Ok(())
    }
    fn unmap_code_memory(
        &mut self,
        base: VAddr,
        src: VAddr,
        size: u64,
        bss: Option<(VAddr, u64)>,
    ) -> std::result::Result<(), ResultCode> {
        if let Some((bss_src, bss_size)) = bss
            && bss_size > 0
        {
            self.process.memory.unmap_process_code(base.add(size), bss_src, bss_size)?;
        }
        self.process.memory.unmap_process_code(base, src, size)
    }
}
