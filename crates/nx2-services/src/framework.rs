//! What every interface is made of: a table of commands, readers for the parameters, and the log of what was not answered.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_kernel::ipc::{
    Buffer, Direction, EventId, Give, KernelCalls, Outcome, Protocol, Reply, Request, Session,
};
use nx2_mem::AddressSpace;
use nx2_types::{ResultCode, VAddr};

/// Codes that the framework itself answers with. the upstream reference has none of them: it answers a bad request with success. They are
/// from public descriptions of the message format, and not checked on a console.
pub mod results {
    use nx2_types::ResultCode;

    /// The parameters are shorter than the command's, or a buffer is missing or too small.
    pub const TOO_SHORT: ResultCode = ResultCode::new(10, 202);
    /// The command is not known, or nothing answers it yet.
    #[allow(dead_code)]
    pub const UNKNOWN_COMMAND: ResultCode = ResultCode::new(10, 221);
    /// A buffer is not in memory that the caller can use.
    pub const BAD_MEMORY: ResultCode = ResultCode::new(1, 106);
    /// A failure without a code of its own. the upstream reference uses it where the console's code is not known.
    pub const UNKNOWN: ResultCode = ResultCode(u32::MAX);
}

/// Why a command has no answer yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Halt {
    /// It failed.
    Error(ResultCode),
    /// It is asked again when this is signalled.
    Wait(EventId),
    /// The machine stops, as it is strict.
    Stop(String),
}

impl From<ResultCode> for Halt {
    fn from(code: ResultCode) -> Self {
        Self::Error(code)
    }
}

/// What a handler gives back.
pub type Answer = Result<Reply, Halt>;
/// What answers a command.
pub type Handler<T> = fn(&mut T, &mut Call<'_>) -> Answer;

/// What an answer rests on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// It does what the command is for.
    Real,
    /// A constant, or success with nothing done.
    Fixed,
    /// What the command means is a guess too.
    Guess,
}

/// One command of an interface.
pub struct Command<T: 'static> {
    /// Its number.
    pub number: u32,
    /// Its name, with "(guessed)" where the upstream reference says so.
    pub name: &'static str,
    /// Bytes of its parameters. A shorter request is refused before the handler runs.
    pub input: usize,
    /// Bytes of the values it answers with.
    pub output: usize,
    /// What answers it, if anything does, and what that rests on.
    pub handler: Option<(Basis, Handler<T>)>,
}

/// A command that works.
pub const fn real<T>(
    number: u32,
    name: &'static str,
    input: usize,
    output: usize,
    handler: Handler<T>,
) -> Command<T> {
    Command { number, name, input, output, handler: Some((Basis::Real, handler)) }
}

/// A command that is answered with a constant, or that does nothing.
pub const fn fixed<T>(
    number: u32,
    name: &'static str,
    input: usize,
    output: usize,
    handler: Handler<T>,
) -> Command<T> {
    Command { number, name, input, output, handler: Some((Basis::Fixed, handler)) }
}

/// A command whose meaning is a guess.
pub const fn guess<T>(
    number: u32,
    name: &'static str,
    input: usize,
    output: usize,
    handler: Handler<T>,
) -> Command<T> {
    Command { number, name, input, output, handler: Some((Basis::Guess, handler)) }
}

/// A command that is only known by name.
pub const fn named<T>(number: u32, name: &'static str) -> Command<T> {
    Command { number, name, input: 0, output: 0, handler: None }
}

/// An interface of a service.
pub trait Interface: Send + Sized + 'static {
    /// Its name.
    const NAME: &'static str;
    /// Its commands, by number.
    const CMIF: &'static [Command<Self>] = &[];
    /// Its commands in the shorter form, by number.
    const TIPC: &'static [Command<Self>] = &[];
    /// Its number, from [`token`], when a game can give the session back to a service.
    fn token(&self) -> u64 {
        0
    }
    /// The last handle was closed.
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        let _ = kernel;
    }
}

/// A new number for a session. It is never used again, and never 0.
pub(crate) fn token() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn find<T: Interface>(protocol: Protocol, number: u32) -> Option<&'static Command<T>> {
    let table = match protocol {
        Protocol::Cmif => T::CMIF,
        Protocol::Tipc => T::TIPC,
    };
    table.binary_search_by_key(&number, |c| c.number).ok().map(|at| &table[at])
}

/// A command that a game sent and that nothing answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Unanswered {
    /// The interface.
    pub interface: &'static str,
    /// How it was written.
    pub protocol: Protocol,
    /// Its number.
    pub command: u32,
    /// Its name, if it has one.
    pub name: Option<&'static str>,
}

impl std::fmt::Display for Unanswered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let form = if self.protocol == Protocol::Tipc { " (TIPC)" } else { "" };
        let name = self.name.unwrap_or("unknown");
        write!(f, "{} {}{form}: {name} is not answered", self.interface, self.command)
    }
}

#[derive(Default)]
struct Pages {
    seen: HashSet<Unanswered>,
    missing: HashSet<String>,
    lines: VecDeque<String>,
}

/// Bytes of an auto-stubbed reply: 32 zeroed 32-bit words (upstream `StubZeroedWords` in `service.cpp`).
pub(crate) const STUB_ZEROED_BYTES: usize = 32 * 4;

/// What the services have to say to the developer. A handle that is cheap to clone.
#[derive(Clone)]
pub struct Journal {
    strict: bool,
    pages: Arc<Mutex<Pages>>,
}

impl Journal {
    /// Lines that are kept until somebody takes them. The oldest go first.
    const KEPT: usize = 4096;

    pub(crate) fn new(strict: bool) -> Self {
        Self { strict, pages: Arc::default() }
    }

    /// Whether unknown services or commands stop the machine instead of returning an auto-stub.
    #[must_use]
    pub(crate) fn is_strict(&self) -> bool {
        self.strict
    }

    fn pages(&self) -> MutexGuard<'_, Pages> {
        self.pages.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds a line.
    pub fn say(&self, line: impl Into<String>) {
        let mut pages = self.pages();
        if pages.lines.len() == Self::KEPT {
            pages.lines.pop_front();
        }
        pages.lines.push_back(line.into());
    }

    /// Takes the lines since the last time.
    #[must_use]
    pub fn take_lines(&self) -> Vec<String> {
        self.pages().lines.drain(..).collect()
    }

    /// Adds a line that was not there before. Of very many different ones, only the first.
    pub(crate) fn once(&self, what: String) {
        let mut pages = self.pages();
        let new = pages.missing.len() < Self::KEPT && pages.missing.insert(what.clone());
        drop(pages);
        if new {
            self.say(what);
        }
    }

    /// The same for something inside of a command, such as a driver's call. The command goes on with its own error.
    pub(crate) fn missing(&self, what: String) -> Result<(), Halt> {
        if self.pages().missing.insert(what.clone()) {
            self.say(what.clone());
        }
        if self.strict { Err(Halt::Stop(what)) } else { Ok(()) }
    }

    /// What becomes of a command that nothing answers: logged once, then the reference zeroed auto-stub
    /// reply (`ResultSuccess` + 32 zeroed words) in normal mode, or the end with `strict`.
    pub(crate) fn unanswered(&self, what: Unanswered) -> Outcome {
        let new = self.pages().seen.insert(what);
        if new {
            self.say(what.to_string());
        }
        if self.strict {
            return Outcome::Stop(what.to_string());
        }
        Outcome::Reply(Reply::with(vec![0; STUB_ZEROED_BYTES]))
    }
}

/// An interface that is open.
pub(crate) struct Open<T> {
    object: T,
    journal: Journal,
}

/// Opens an interface.
pub(crate) fn open<T: Interface>(object: T, journal: &Journal) -> Box<dyn Session> {
    Box::new(Open { object, journal: journal.clone() })
}

impl<T: Interface> Session for Open<T> {
    fn name(&self) -> &'static str {
        T::NAME
    }

    fn command_name(&self, protocol: Protocol, command: u32) -> Option<&'static str> {
        find::<T>(protocol, command).map(|c| c.name)
    }

    fn token(&self) -> u64 {
        self.object.token()
    }

    fn request(&mut self, request: &Request<'_>, kernel: &mut dyn KernelCalls) -> Outcome {
        let command = find::<T>(request.protocol, request.command);
        let Some((command, (_, handler))) = command.and_then(|c| Some((c, c.handler?))) else {
            return self.journal.unanswered(Unanswered {
                interface: T::NAME,
                protocol: request.protocol,
                command: request.command,
                name: command.map(|c| c.name),
            });
        };
        if request.data.len() < command.input {
            self.journal.say(format!(
                "{} {} {}: {} bytes of parameters, and it takes {}",
                T::NAME,
                command.number,
                command.name,
                request.data.len(),
                command.input
            ));
            return Outcome::Reply(Reply::error(results::TOO_SHORT));
        }
        let pointers =
            request.buffers.iter().filter(|b| b.pointer && b.direction == Direction::Out);
        let written = vec![0; pointers.count()];
        let mut call = Call { request, kernel, journal: &self.journal, written, later: None };
        match handler(&mut self.object, &mut call) {
            Ok(mut reply) => {
                debug_assert_eq!(
                    reply.data.len(),
                    command.output,
                    "{} {}: the reply has another size than its table says",
                    T::NAME,
                    command.name
                );
                // Zeros up to a whole word, so that no byte of the request is left in the message.
                reply.data.resize(reply.data.len().next_multiple_of(4), 0);
                reply.pointer_sizes = call.written;
                match call.later {
                    None => Outcome::Reply(reply),
                    Some(work) => Outcome::Later(Box::new(move || work(reply))),
                }
            }
            Err(Halt::Error(code)) => Outcome::Reply(Reply::error(code)),
            Err(Halt::Wait(event)) => Outcome::Pending(event),
            Err(Halt::Stop(what)) => Outcome::Stop(what),
        }
    }

    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.object.close(kernel);
    }
}

/// Writes `size` bytes from `address` on in parts, each as `give` makes it for its place.
fn fill(
    memory: &AddressSpace,
    address: VAddr,
    size: u64,
    mut give: impl FnMut(u64, &mut [u8]) -> Result<(), ResultCode>,
) -> Result<(), ResultCode> {
    let mut part = vec![0; size.min(PART) as usize];
    for at in (0..size).step_by(PART as usize) {
        let part = &mut part[..(size - at).min(PART) as usize];
        give(at, part)?;
        let to = VAddr(address.0.wrapping_add(at));
        memory.copy_in(to, part).map_err(|_| results::BAD_MEMORY)?;
    }
    Ok(())
}

/// A request while it is answered.
pub struct Call<'a> {
    /// The message.
    pub request: &'a Request<'a>,
    /// The kernel.
    pub kernel: &'a mut dyn KernelCalls,
    /// The log.
    pub journal: &'a Journal,
    written: Vec<u64>,
    later: Option<Box<dyn FnOnce(Reply) -> Reply + Send>>,
}

impl<'a> Call<'a> {
    /// Its parameters, from the first.
    #[must_use]
    pub fn params(&self) -> Params<'a> {
        Params { data: self.request.data, at: 0 }
    }

    /// An answer that is a new session.
    pub fn session<T: Interface>(&self, object: T) -> Answer {
        Ok(Reply { sessions: vec![open(object, self.journal)], ..Reply::ok() })
    }

    /// The caller's memory.
    #[must_use]
    pub fn memory(&self) -> &AddressSpace {
        self.kernel.memory()
    }

    /// Nanoseconds since the console was switched on.
    #[must_use]
    pub fn uptime_ns(&self) -> i64 {
        crate::time::nanoseconds(self.kernel.clock().ticks())
    }

    fn pick(&self, out: bool, index: usize) -> Option<(usize, Buffer)> {
        // A caller can offer both kinds for one buffer, and leaves one of them empty.
        let of = |pointer: bool| {
            self.request
                .buffers
                .iter()
                .filter(move |b| {
                    b.pointer == pointer
                        && match b.direction {
                            Direction::InOut => true,
                            Direction::Out => out,
                            Direction::In => !out,
                        }
                })
                .copied()
                .nth(index)
                .map(|b| (index, b))
        };
        of(false).filter(|(_, b)| b.size != 0).or_else(|| of(true)).or_else(|| of(false))
    }

    /// The size of a buffer that is written. Zero when there is none.
    #[must_use]
    pub fn output_size(&self, index: usize) -> usize {
        self.pick(true, index).map_or(0, |(_, b)| usize::try_from(b.size).unwrap_or(usize::MAX))
    }

    /// Reads a whole buffer.
    pub fn read(&self, index: usize) -> Result<Vec<u8>, ResultCode> {
        /// More than any of these commands takes, so that a wrong size does not take the host's memory.
        const MOST: u64 = 16 << 20;
        let (_, buffer) = self.pick(false, index).ok_or(results::TOO_SHORT)?;
        if buffer.size > MOST {
            return Err(results::TOO_SHORT);
        }
        let mut data = vec![0; buffer.size as usize];
        self.memory().copy_out(buffer.address, &mut data).map_err(|_| results::BAD_MEMORY)?;
        Ok(data)
    }

    /// Reads a buffer of at least `N` bytes.
    pub fn read_array<const N: usize>(&self, index: usize) -> Result<[u8; N], ResultCode> {
        let (_, buffer) = self.pick(false, index).ok_or(results::TOO_SHORT)?;
        if buffer.size < N as u64 {
            return Err(results::TOO_SHORT);
        }
        let mut data = [0; N];
        self.memory().copy_out(buffer.address, &mut data).map_err(|_| results::BAD_MEMORY)?;
        Ok(data)
    }

    /// The size of a buffer that is read. Zero when there is none.
    #[must_use]
    pub fn input_size(&self, index: usize) -> u64 {
        self.pick(false, index).map_or(0, |(_, b)| b.size)
    }

    /// Reads the first `size` bytes of a buffer in parts, and gives each to `take` with its place.
    pub fn drain(
        &self,
        index: usize,
        size: u64,
        mut take: impl FnMut(&Self, u64, &[u8]) -> Result<(), ResultCode>,
    ) -> Result<(), ResultCode> {
        if self.input_size(index) < size {
            return Err(results::TOO_SHORT);
        }
        let Some((_, buffer)) = self.pick(false, index) else { return Ok(()) };
        let mut part = vec![0; size.min(PART) as usize];
        for at in (0..size).step_by(PART as usize) {
            let part = &mut part[..(size - at).min(PART) as usize];
            let from = VAddr(buffer.address.0.wrapping_add(at));
            self.memory().copy_out(from, part).map_err(|_| results::BAD_MEMORY)?;
            take(self, at, part)?;
        }
        Ok(())
    }

    /// Writes the first `size` bytes of a buffer in parts, each as `give` makes it for its place.
    pub fn fill(
        &mut self,
        index: usize,
        size: u64,
        mut give: impl FnMut(&Self, u64, &mut [u8]) -> Result<(), ResultCode>,
    ) -> Result<(), ResultCode> {
        let Some(address) = self.filled(index, size)? else { return Ok(()) };
        fill(self.memory(), address, size, |at, part| give(self, at, part))
    }

    /// The same, for what can take long: `give` runs after the command, on another thread, when it is much. The answer that
    /// the command gives waits for it, and an error of `give` takes its place.
    pub fn fill_later(
        &mut self,
        index: usize,
        size: u64,
        give: impl FnMut(u64, &mut [u8]) -> Result<(), ResultCode> + Send + 'static,
    ) -> Result<(), ResultCode> {
        /// Less than this is read faster than another thread wakes up.
        const MUCH: u64 = 16 << 10;
        let Some(address) = self.filled(index, size)? else { return Ok(()) };
        if size < MUCH {
            return fill(self.memory(), address, size, give);
        }
        let memory = self.memory().clone();
        self.later = Some(Box::new(move |reply| match fill(&memory, address, size, give) {
            Ok(()) => reply,
            Err(code) => Reply::error(code),
        }));
        Ok(())
    }

    /// Runs `work` off the kernel lock on a worker thread to produce the final [`Reply`].
    pub fn reply_later(&mut self, work: impl FnOnce() -> Reply + Send + 'static) {
        self.later = Some(Box::new(move |_| work()));
    }

    /// Where a buffer is that gets `size` bytes. Notes that in the answer.
    fn filled(&mut self, index: usize, size: u64) -> Result<Option<VAddr>, ResultCode> {
        let picked = self.pick(true, index);
        if picked.map_or(0, |(_, b)| b.size) < size {
            return Err(results::TOO_SHORT);
        }
        let Some((place, buffer)) = picked else { return Ok(None) };
        if buffer.pointer
            && let Some(written) = self.written.get_mut(place)
        {
            *written = size;
        }
        Ok(Some(buffer.address))
    }

    /// Writes a buffer from its start. It has to be large enough.
    pub fn write(&mut self, index: usize, data: &[u8]) -> Result<(), ResultCode> {
        let (place, buffer) = self.pick(true, index).ok_or(results::TOO_SHORT)?;
        if buffer.size < data.len() as u64 {
            return Err(results::TOO_SHORT);
        }
        self.memory().copy_in(buffer.address, data).map_err(|_| results::BAD_MEMORY)?;
        if buffer.pointer
            && let Some(written) = self.written.get_mut(place)
        {
            *written = data.len() as u64;
        }
        Ok(())
    }

    /// Writes as many whole items as fit, and returns how many.
    pub fn write_items<const N: usize>(
        &mut self,
        index: usize,
        items: &[[u8; N]],
    ) -> Result<usize, ResultCode> {
        let count = items.len().min(self.output_size(index) / N);
        if count != 0 {
            self.write(index, items[..count].as_flattened())?;
        }
        Ok(count)
    }
}

/// Bytes that are copied at a time, for data of any size.
const PART: u64 = 1 << 20;

/// Success without values.
pub(crate) fn done() -> Answer {
    Ok(Reply::ok())
}

/// An answer that is an event, and no values.
pub(crate) fn event(event: EventId) -> Answer {
    Ok(Reply { copies: vec![Give::Event(event)], ..Reply::ok() })
}

/// Reads parameters in their order, each at a multiple of its size.
pub struct Params<'a> {
    data: &'a [u8],
    at: usize,
}

impl Params<'_> {
    /// `N` bytes at a multiple of `align`.
    pub fn bytes<const N: usize>(&mut self, align: usize) -> Result<[u8; N], ResultCode> {
        let start = self.at.next_multiple_of(align);
        let part = self.data.get(start..start + N).ok_or(results::TOO_SHORT)?;
        self.at = start + N;
        Ok(part.try_into().expect("the slice has N bytes"))
    }
    /// A byte that is 0 or not.
    pub fn bool(&mut self) -> Result<bool, ResultCode> {
        Ok(self.bytes::<1>(1)?[0] != 0)
    }
    /// 32 bits.
    pub fn u32(&mut self) -> Result<u32, ResultCode> {
        Ok(u32::from_le_bytes(self.bytes(4)?))
    }
    /// A 32-bit float.
    pub fn f32(&mut self) -> Result<f32, ResultCode> {
        Ok(f32::from_le_bytes(self.bytes(4)?))
    }
    /// 64 bits.
    pub fn u64(&mut self) -> Result<u64, ResultCode> {
        Ok(u64::from_le_bytes(self.bytes(8)?))
    }
    /// 64 bits with a sign.
    pub fn i64(&mut self) -> Result<i64, ResultCode> {
        Ok(i64::from_le_bytes(self.bytes(8)?))
    }
}

/// Writes values one after another, each at a multiple of its size.
#[derive(Default)]
pub struct Out(Vec<u8>);

impl Out {
    /// Nothing yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    /// Bytes at a multiple of `align`.
    #[must_use]
    pub fn bytes(mut self, align: usize, data: &[u8]) -> Self {
        self.0.resize(self.0.len().next_multiple_of(align), 0);
        self.0.extend_from_slice(data);
        self
    }
    /// A byte.
    #[must_use]
    pub fn u8(self, value: u8) -> Self {
        self.bytes(1, &[value])
    }
    /// A byte that is 0 or 1.
    #[must_use]
    pub fn bool(self, value: bool) -> Self {
        self.u8(value.into())
    }
    /// 16 bits.
    #[must_use]
    pub fn u16(self, value: u16) -> Self {
        self.bytes(2, &value.to_le_bytes())
    }
    /// 32 bits.
    #[must_use]
    pub fn u32(self, value: u32) -> Self {
        self.bytes(4, &value.to_le_bytes())
    }
    /// 32 bits with a sign.
    #[must_use]
    pub fn i32(self, value: i32) -> Self {
        self.bytes(4, &value.to_le_bytes())
    }
    /// A 32-bit float.
    #[must_use]
    pub fn f32(self, value: f32) -> Self {
        self.bytes(4, &value.to_le_bytes())
    }
    /// 64 bits.
    #[must_use]
    pub fn u64(self, value: u64) -> Self {
        self.bytes(8, &value.to_le_bytes())
    }
    /// 64 bits with a sign.
    #[must_use]
    pub fn i64(self, value: i64) -> Self {
        self.bytes(8, &value.to_le_bytes())
    }
    /// The bytes so far.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }
    /// Success with these values.
    pub fn reply(self) -> Answer {
        Ok(Reply::with(self.0))
    }
}

/// Events that are made when a game first asks for them, by a name of the interface's own.
pub(crate) struct Events<K>(Vec<(K, EventId)>);

impl<K> Default for Events<K> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<K: PartialEq> Events<K> {
    /// The event, and whether it was made now. An event stays signalled until somebody clears it, as all of the
    /// console's do.
    pub fn get(&mut self, key: K, kernel: &mut dyn KernelCalls) -> (EventId, bool) {
        if let Some((_, event)) = self.0.iter().find(|(k, _)| *k == key) {
            return (*event, false);
        }
        let event = kernel.create_event();
        self.0.push((key, event));
        (event, true)
    }

    /// Closes those with such a key.
    pub fn close_some(&mut self, kernel: &mut dyn KernelCalls, mine: impl Fn(&K) -> bool) {
        for (_, event) in self.0.extract_if(.., |(key, _)| mine(key)) {
            kernel.close_event(event);
        }
    }

    /// Closes all of them.
    pub fn close(&mut self, kernel: &mut dyn KernelCalls) {
        for (_, event) in self.0.drain(..) {
            kernel.close_event(event);
        }
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, InOut, Out as Write};

    use super::*;
    use crate::testing::{FakeKernel, Probe, buffer, memory};

    #[test]
    fn a_line_comes_once() {
        let journal = Journal::new(true);
        for line in ["a", "b", "a"] {
            journal.once(line.into());
        }
        assert_eq!(journal.take_lines(), ["a", "b"]);
    }

    struct Sample;

    impl Sample {
        fn mix(&mut self, call: &mut Call<'_>) -> Answer {
            let mut params = call.params();
            let (flag, long, byte) = (params.bool()?, params.i64()?, params.bytes::<1>(1)?[0]);
            Out::new().bool(flag).i64(long).u8(byte).reply()
        }
        fn wait(&mut self, call: &mut Call<'_>) -> Answer {
            Err(Halt::Wait(call.kernel.create_event()))
        }
        fn copy(&mut self, call: &mut Call<'_>) -> Answer {
            let data = call.read(0)?;
            call.write(1, &data)?;
            done()
        }
    }

    impl Interface for Sample {
        const NAME: &'static str = "Sample";
        const CMIF: &'static [Command<Self>] = &[
            real(0, "Mix", 17, 17, Self::mix),
            real(1, "Wait", 0, 0, Self::wait),
            real(2, "Copy", 0, 0, Self::copy),
        ];
    }

    #[test]
    fn values_are_at_multiples_of_their_size_and_the_reply_ends_with_zeros() {
        let kernel = &mut FakeKernel::new();
        let mut sample = Probe::new(Sample);
        // What is between the values is the caller's rubbish, and none of it comes back.
        let request = b"\x01???????\x02\0\0\0\0\0\0\x80\x03???";
        let expected = b"\x01\0\0\0\0\0\0\0\x02\0\0\0\0\0\0\x80\x03\0\0\0";
        sample.gives(kernel, 0, request, expected);
        sample.fails(kernel, 0, &request[..16], results::TOO_SHORT);
    }

    #[test]
    fn a_command_can_wait() {
        let kernel = &mut FakeKernel::new();
        let request = Request {
            protocol: Protocol::Cmif,
            command: 1,
            data: &[],
            copied: &[],
            moved: &[],
            objects: &[],
            buffers: &[],
            pid: None,
        };
        let outcome = open(Sample, &Journal::new(false)).request(&request, kernel);
        assert!(matches!(outcome, Outcome::Pending(_)));
    }

    #[test]
    fn buffers_are_checked() {
        let kernel = &mut FakeKernel::new();
        let mut sample = Probe::new(Sample);
        kernel.space.copy_in(nx2_types::VAddr(crate::testing::AT), b"data").expect("mapped");
        let from = buffer(0, 4, In, false);
        let first = buffer(0x10, 4, Write, true);
        let ok = [from, first, buffer(0x20, 9, Write, true)];
        let reply = sample.full(kernel, 2, &[], &ok, &[]);
        assert_eq!((reply.result, reply.pointer_sizes), (ResultCode::SUCCESS, vec![0, 4]));
        assert_eq!(memory(kernel, 0x20, 5), *b"data\0");
        let far = 1 << 30;
        for (buffers, code) in [
            (vec![], results::TOO_SHORT),
            (vec![from, first], results::TOO_SHORT),
            (vec![from, first, buffer(0, 3, InOut, true)], results::TOO_SHORT),
            (vec![buffer(0, u64::MAX, In, false), first, first], results::TOO_SHORT),
            (vec![buffer(far, 4, In, false), first, first], results::BAD_MEMORY),
            (vec![from, first, buffer(far, 4, Write, true)], results::BAD_MEMORY),
        ] {
            assert_eq!(sample.full(kernel, 2, &[], &buffers, &[]).result, code);
        }
    }
}
