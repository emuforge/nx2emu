//! Messages to a service of our own.

use std::sync::atomic::AtomicU64;

use super::waits::{self, B, Random, SHARED, ends_with, if_not_zero, save_shared, thread};
use super::*;
use crate::ipc::{Direction, EventId, Give, Object, Outcome, Protocol, Reply, Request, Signal};
use nx2_types::PAddr;

/// A service that says what it was sent.
struct Desk {
    number: u32,
    waits: Option<EventId>,
    /// Answers that came late, and sessions that were closed.
    late: Arc<AtomicU64>,
    closed: Arc<AtomicU64>,
    /// What request 7 signals.
    shared: Arc<Mutex<Vec<Arc<dyn Signal>>>>,
    hold: Option<(Box<dyn Send + Sync>, PAddr)>,
}

impl Desk {
    fn new(number: u32, desks: &Desks) -> Self {
        let Desks { late, closed, shared } = desks;
        let (late, closed, shared) = (late.clone(), closed.clone(), shared.clone());
        Self { number, waits: None, late, closed, shared, hold: None }
    }
}

impl Session for Desk {
    fn name(&self) -> &'static str {
        "desk"
    }
    fn command_name(&self, _: Protocol, _: u32) -> Option<&'static str> {
        None
    }
    fn close(&mut self, _: &mut dyn KernelCalls) {
        self.closed.fetch_add(1, Ordering::Relaxed);
    }
    fn request(&mut self, request: &Request<'_>, kernel: &mut dyn KernelCalls) -> Outcome {
        let desks = || Desks {
            late: self.late.clone(),
            closed: self.closed.clone(),
            shared: self.shared.clone(),
        };
        Outcome::Reply(match request.command {
            // Its number and what came.
            0 => Reply::with(
                [self.number.to_le_bytes(), request.data[..4].try_into().unwrap()].concat(),
            ),
            // A new session with the number that is asked for.
            1 => {
                let number = u32::from_le_bytes(request.data[..4].try_into().unwrap());
                let new = Self::new(number, &desks());
                Reply { sessions: vec![Box::new(new)], ..Reply::ok() }
            }
            // Copies one buffer to the other, turned round.
            2 => {
                let [from, to] = request.buffers else { panic!("{:?}", request.buffers) };
                assert_eq!((from.direction, to.direction), (Direction::In, Direction::Out));
                let mut bytes = vec![0; from.size as usize];
                kernel.memory().copy_out(from.address, &mut bytes).unwrap();
                bytes.reverse();
                kernel.memory().copy_in(to.address, &bytes).unwrap();
                Reply::ok()
            }
            // An event that is signalled later, from a thread of the host.
            3 => match self.waits.take() {
                None => {
                    let event = kernel.create_event();
                    let signal = kernel.signaller(event);
                    let late = self.late.fetch_add(1, Ordering::Relaxed);
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_micros(late * 37 % 150));
                        signal.signal();
                    });
                    self.waits = Some(event);
                    return Outcome::Pending(event);
                }
                Some(event) => {
                    assert!(kernel.is_signalled(event));
                    kernel.close_event(event);
                    Reply::ok()
                }
            },
            // Shared memory with a number in it, and an event that is signalled.
            4 => {
                let memory = kernel.create_shared_memory(0x2000, false).unwrap();
                let pieces = kernel.memory_pieces(memory);
                kernel.memory().memory().write(pieces[0].0.add(8), 0x55u64);
                let event = kernel.create_event();
                kernel.signal(event);
                Reply { copies: vec![Give::Memory(memory), Give::Event(event)], ..Reply::ok() }
            }
            // What transfer memory holds.
            5 => {
                let [Object::Memory(memory)] = request.copied else {
                    panic!("{:?}", request.copied)
                };
                assert_eq!(request.pid, Some(0x51));
                let pieces = kernel.memory_pieces(*memory);
                Reply::with(kernel.memory().memory().read::<u64>(pieces[0].0).to_le_bytes())
            }
            // Signals an event each time that the program signals the first that it is given.
            6 => {
                let [Object::Event { event, writable: true }] = request.copied else {
                    panic!("{:?}", request.copied)
                };
                let answer = kernel.create_event();
                let signal = kernel.signaller(answer);
                kernel.on_signalled(*event, Box::new(move || signal.signal()));
                Reply { copies: vec![Give::Event(answer)], ..Reply::ok() }
            }
            // Signals the event of the one that asks 8, from inside this request and as if from another thread.
            7 => {
                let events = self.shared.lock().unwrap();
                events.iter().for_each(|signal| signal.signal());
                Reply::ok()
            }
            // An event that a request of another session signals.
            8 => {
                let event = kernel.create_event();
                self.shared.lock().unwrap().push(kernel.signaller(event));
                Reply { copies: vec![Give::Event(event)], ..Reply::ok() }
            }
            // An event that is signalled inside of the request that waits for it.
            9 => match self.waits.take() {
                None => {
                    let event = kernel.create_event();
                    kernel.signaller(event).signal();
                    self.waits = Some(event);
                    return Outcome::Pending(event);
                }
                Some(event) => {
                    kernel.close_event(event);
                    Reply::ok()
                }
            },
            // Holds the pages of transfer memory, and lets go of them on another thread at the next request.
            10 => {
                match (request.copied, self.hold.take()) {
                    (_, Some(hold)) => std::thread::spawn(move || drop(hold)).join().unwrap(),
                    ([Object::Memory(memory)], None) => {
                        let pieces = kernel.memory_pieces(*memory);
                        self.hold = Some((kernel.hold_pages(&pieces), pieces[0].0));
                    }
                    _ => panic!("{:?}", request.copied),
                }
                Reply::ok()
            }
            // What the held memory has at its start.
            11 => {
                let at = self.hold.as_ref().unwrap().1;
                Reply::with(kernel.memory().memory().read::<u64>(at).to_le_bytes())
            }
            // An answer from a thread of the host, a moment later: what came, and a new session.
            12 => {
                let late = self.late.clone();
                let data = request.data[..4].to_vec();
                let new = Self::new(12, &desks());
                return Outcome::Later(Box::new(move || {
                    let late = late.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(Duration::from_micros(late * 37 % 150));
                    Reply { sessions: vec![Box::new(new)], ..Reply::with(data) }
                }));
            }
            // An answer that comes after somebody has asked 14.
            13 => {
                let late = self.late.clone();
                return Outcome::Later(Box::new(move || {
                    let start = Instant::now();
                    while late.load(Ordering::Relaxed) == 0 {
                        if start.elapsed() > Duration::from_secs(20) {
                            return Reply::error(TIMED_OUT);
                        }
                        std::thread::yield_now();
                    }
                    Reply::ok()
                }));
            }
            14 => {
                self.late.store(1, Ordering::Relaxed);
                Reply::ok()
            }
            15 => return Outcome::Later(Box::new(|| panic!("the test wants it"))),
            _ => Reply::error(NOT_IMPLEMENTED),
        })
    }
}

#[derive(Default)]
struct Desks {
    late: Arc<AtomicU64>,
    closed: Arc<AtomicU64>,
    shared: Arc<Mutex<Vec<Arc<dyn Signal>>>>,
}

impl Services for Desks {
    fn connect(
        &mut self,
        port: &str,
        _: &mut dyn KernelCalls,
    ) -> std::result::Result<Box<dyn Session>, ResultCode> {
        check(port == "desk", NOT_FOUND)?;
        Ok(Box::new(Desk::new(1, self)))
    }
}

const SFCI: u32 = u32::from_le_bytes(*b"SFCI");
const NAME: u64 = SHARED + 0x40;

impl Program {
    /// X27 is the message, and the port's name is in memory.
    fn prepare(&mut self) -> &mut Self {
        self.word(0xd53b_d07b)
            .put(9, NAME)
            .put(10, u64::from_le_bytes(*b"desk\0\0\0\0"))
            .store(10, 9)
    }
    /// Connects, with the handle in X24.
    fn connect(&mut self) -> &mut Self {
        self.ask(0x1f, &[0, NAME]).copy(24, 1)
    }
    /// Writes a message and sends it to the handle in a register.
    fn send(&mut self, handle: u32, words: &[u32]) -> &mut Self {
        for (n, &word) in words.iter().enumerate() {
            self.put(10, word.into()).word(0xb900_0000 | (n as u32) << 10 | 27 << 5 | 10);
        }
        self.copy(0, handle).svc(0x21)
    }
    /// `LDR Wto` of a word of the message.
    fn answer(&mut self, to: u32, word: u32) -> &mut Self {
        self.word(0xb940_0000 | word << 10 | 27 << 5 | to)
    }
}

/// A request in the older form with one parameter.
fn cmif(command: u32, value: u32) -> [u32; 13] {
    [4, 9, 0, 0, SFCI, 0, command, 0, value, 0, 0, 0, 0]
}

#[test]
fn sessions_are_opened_copied_and_closed() {
    let mut program = Program::new();
    program.prepare();
    program.ask(0x1f, &[0, NAME + 1]).save(0).connect().save(0);
    program
        .send(24, &cmif(0, 7))
        .save(0)
        .answer(1, 6)
        .save(1)
        .answer(1, 8)
        .save(1)
        .answer(1, 9)
        .save(1);
    // Another session, by the shorter form: its handle is moved.
    program.send(24, &[17, 1, 9]).answer(25, 3).answer(1, 4).save(1);
    program.send(25, &cmif(0, 8)).answer(1, 8).save(1);
    // A copy of it, which stays when the first is closed.
    program.send(25, &[5, 8, 0, 0, SFCI, 0, 2, 0]).answer(26, 3).send(25, &[2, 0]).save(0);
    program.send(25, &cmif(0, 8)).save(0).copy(0, 25).svc(0x16).save(0);
    program.send(26, &cmif(0, 8)).save(0).answer(1, 8).save(1);
    program.copy(0, 26).svc(0x16).send(26, &cmif(0, 8)).save(0).svc(7);
    let desks = Desks::default();
    let closed = desks.closed.clone();
    let got: [u64; 14] = ends_with(Test::with(&program, true, Box::new(desks)), "sessions");
    let kernel = |description| u64::from(ResultCode::new(1, description).0);
    assert_eq!(got[..2], [kernel(121), 0]);
    assert_eq!(got[2..6], [0, 0, 1, 7]);
    assert_eq!(got[6..8], [0, 9]);
    assert_eq!(got[8..11], [kernel(123), kernel(123), 0]);
    assert_eq!(got[11..], [0u64, 9, kernel(114)]);
    assert_eq!(closed.load(Ordering::Relaxed), 1);
}

#[test]
fn a_domain_has_several_objects() {
    let mut program = Program::new();
    program.prepare().connect().send(24, &[5, 8, 0, 0, SFCI, 0, 0, 0]).save(0).answer(1, 8).save(1);
    let ask = |object: u32, command: u32, value: u32| {
        [4, 13, 0, 0, 1 | 20 << 16, object, 0, 0, SFCI, 0, command, 0, value, 0, 0, 0, 0]
    };
    // The new object's number comes behind the answer: 2 and 3.
    program.send(24, &ask(1, 1, 50)).answer(1, 4).save(1).answer(1, 12).save(1);
    program.send(24, &ask(2, 1, 60)).answer(1, 12).save(1);
    program.send(24, &ask(3, 0, 5)).answer(1, 12).save(1).answer(1, 13).save(1);
    // The second is closed: the third is still there, and it is not.
    program.send(24, &[4, 8, 0, 0, 2, 2, 0, 0]).answer(1, 10).save(1);
    program.send(24, &ask(3, 0, 5)).answer(1, 12).save(1);
    program.send(24, &ask(2, 0, 5)).answer(1, 10).save(1).svc(7);
    let got: [u64; 10] = ends_with(Test::with(&program, false, Box::<Desks>::default()), "domain");
    assert_eq!(got, [0, 1, 1, 2, 3, 60, 5, 0, 60, ResultCode::new(10, 261).0.into()]);
}

#[test]
fn buffers_and_memory_reach_the_service() {
    let heap = first_info(4);
    let shared = CODE_START - 0x10_0000;
    let mut program = Program::new();
    program.prepare().connect().call(1, &[0, 4 * MIB]);
    program.put(9, heap).put(10, 0x0102_0304_0506_0708).store(10, 9);
    // One buffer of each kind that goes in and out: a mapped pair, and then a pair through pointers.
    let (low, high) = (heap as u32, (heap >> 32) as u32);
    let mapped = [8, low, high << 28 | (high >> 4) << 2, 8, low + 8, high << 28 | (high >> 4) << 2];
    let mut words = vec![4 | 1 << 20 | 1 << 24, 8];
    words.extend(mapped);
    words.extend([SFCI, 0, 2, 0]);
    program.send(24, &words).save(0).put(9, heap + 8).load(1, 9).save(1);
    let mut words = vec![4 | 1 << 16, 8 | 2 << 10];
    words.extend([8 << 16 | (high & 15) << 12 | (high >> 4) << 6, low, SFCI, 0, 2, 0, 0, 0, 0, 0]);
    words.extend([low + 16, 8 << 16 | high]);
    program.send(24, &words).save(0).put(9, heap + 16).load(1, 9).save(1);
    // Shared memory and an event.
    program.send(24, &cmif(4, 0)).answer(25, 3).answer(26, 4);
    for permission in [3, 1] {
        program.copy(0, 25).put(1, shared).put(2, 0x2000).put(3, permission).svc(0x13).save(0);
    }
    program.put(9, shared + 8).load(1, 9).save(1);
    program.copy(0, 25).put(1, shared).put(2, 0x2000).svc(0x14).save(0);
    program.copy(0, 26).svc(0x17).save(0);
    // Transfer memory: it cannot be used until its handle is closed.
    program.ask(0x15, &[0, heap, 0x1000, 0]).save(0).copy(25, 1);
    program.send(24, &[4, 8 | 1 << 31, 1 | 1 << 1, 0, 0, 0, 0, 0, SFCI, 0, 5, 0]);
    program.answer(1, 8).save(1);
    program.svc(7);
    let handle = program.0.iter().rposition(|&word| word == 0xb900_0000 | 5 << 10 | 27 << 5 | 10);
    // The handle is only known when the program runs.
    program.0[handle.unwrap()] = 0xb900_0000 | 5 << 10 | 27 << 5 | 25;
    let got: [u64; 11] = ends_with(Test::with(&program, true, Box::<Desks>::default()), "buffers");
    let turned = 0x0807_0605_0403_0201;
    assert_eq!(got[..4], [0, turned, 0, turned]);
    assert_eq!(got[4..9], [ResultCode::new(1, 108).0.into(), 0, 0x55, 0, 0]);
    assert_eq!(got[9..], [0, 0x0506_0708]);
}

#[test]
fn a_service_hears_the_games_signals() {
    let mut program = Program::new();
    program.prepare().connect().svc(0x45).copy(25, 1);
    program.send(24, &[4, 8 | 1 << 31, 1 << 1, 0, SFCI, 0, 6, 0]);
    let handle = program.0.iter().rposition(|&word| word == 0xb900_0000 | 3 << 10 | 27 << 5 | 10);
    program.0[handle.unwrap()] = 0xb900_0000 | 3 << 10 | 27 << 5 | 25;
    program.answer(26, 3);
    // It is signalled each time, also when the program's own event was not cleared.
    for _ in 0..2 {
        program.copy(0, 26).svc(0x17).save(0).copy(0, 25).svc(0x11).copy(0, 26).svc(0x17).save(0);
    }
    program.svc(7);
    let got: [u64; 4] = ends_with(Test::with(&program, true, Box::<Desks>::default()), "signals");
    let nothing = INVALID_STATE.0.into();
    assert_eq!(got, [nothing, 0, nothing, 0]);
}

/// Requests signal events by the way for other threads, while the kernel's lock is taken.
#[test]
fn signals_from_inside_a_request_arrive() {
    for seed in 0..8 {
        let mut random = Random(seed + 500);
        let handle = SHARED + 0x20;
        let mut program = Program::new();
        let skip = program.hole(B);
        // The odd threads wait for the event, and the even ones let others signal it. Each round has one of both.
        let waits = thread(&mut program);
        let again = program.here();
        program.ask(0x18, &[0, handle, 1, u64::MAX]).put(9, handle).load_word(0, 9).svc(0x17);
        program.disturb(&mut random).add_shared(SHARED, 1).rounds(again, 40);
        let signals = thread(&mut program);
        program.word(0xd53b_d07b).connect();
        let again = program.here();
        // Not before the last signal was taken.
        let look = program.here();
        program.ask(0xb, &[1000]).put(9, SHARED).load_word(10, 9).compare(10, 20);
        program.branch(waits::NOT_EQUAL, look);
        program.disturb(&mut random).send(24, &cmif(9, 0)).send(24, &cmif(7, 0));
        program.rounds(again, 40);
        program.fill(skip);
        program.prepare().connect().send(24, &cmif(8, 0)).answer(26, 3);
        program.put(9, handle).store_word(26, 9);
        program.start_all(&mut random, |n| if n % 2 == 1 { waits } else { signals }, 2);
        save_shared(&mut program, SHARED);
        program.svc(7);
        let test = Test::with(&program, true, Box::<Desks>::default());
        assert_eq!(ends_with(test, &format!("seed {seed}")), [40]);
    }
}

/// The program gives its whole heap back while a service holds a page of it.
#[test]
fn held_memory_is_not_given_out() {
    let heap = first_info(4);
    let all = (APPLICATION_POOL - RESOURCE - MODULE - STACK) / (2 * MIB) * (2 * MIB);
    let mut program = Program::new();
    program.prepare().connect().ask(1, &[0, 2 * MIB]).put(9, heap).put(10, 0x77).store(10, 9);
    program.ask(0x15, &[0, heap, 0x1000, 3]).copy(25, 1);
    program.send(24, &[4, 8 | 1 << 31, 1 << 1, 0, SFCI, 0, 10, 0]).save(0);
    let handle = program.0.iter().rposition(|&word| word == 0xb900_0000 | 3 << 10 | 27 << 5 | 10);
    program.0[handle.unwrap()] = 0xb900_0000 | 3 << 10 | 27 << 5 | 25;
    program.copy(0, 25).svc(0x16).ask(1, &[0, 0]).save(0);
    // Its queries say that the memory is back.
    program.ask(0x29, &[0, 7, 0xffff_8001, 0]).save(1);
    // The heap can grow, with other pages.
    program.ask(1, &[0, 64 * MIB]).save(0).put(9, heap).load(10, 9).save(10);
    program.send(24, &cmif(11, 0)).answer(1, 8).save(1);
    program.send(24, &cmif(10, 0)).save(0).ask(1, &[0, all]).save(0).svc(7);
    let test = Test::with(&program, true, Box::<Desks>::default());
    let got: [u64; 8] = ends_with(test, "holds");
    assert_eq!(got, [0, 0, MODULE + STACK + RESOURCE, 0, 0, 0x77, 0, 0]);
}

/// Requests that are answered when a thread of the host signals an event.
#[test]
fn no_answer_is_lost() {
    for seed in 0..12 {
        let mut random = Random(seed + 400);
        let mut program = Program::new();
        let skip = program.hole(B);
        let entry = thread(&mut program);
        program.word(0xd53b_d07b).connect();
        let again = program.here();
        program.disturb(&mut random).send(24, &cmif(3, 0));
        let failed = program.hole(if_not_zero(0));
        program.add_shared(SHARED, 1);
        program.fill(failed);
        program.rounds(again, 40);
        program.fill(skip);
        program.prepare().start_all(&mut random, |_| entry, 12);
        save_shared(&mut program, SHARED);
        program.svc(7);
        let desks = Desks::default();
        let late = desks.late.clone();
        let what = format!("seed {seed}");
        assert_eq!(ends_with(Test::with(&program, true, Box::new(desks)), &what), [480]);
        assert_eq!(late.load(Ordering::Relaxed), 480);
    }
}

/// Requests that a thread of the host answers. Each gets its own answer, with a handle that it closes.
#[test]
fn no_later_answer_is_lost() {
    for seed in 0..12 {
        let mut random = Random(seed + 600);
        let mut program = Program::new();
        let skip = program.hole(B);
        let entry = thread(&mut program);
        program.word(0xd53b_d07b).copy(21, 0).connect();
        let again = program.here();
        program.disturb(&mut random).send(24, &cmif(12, 0));
        // The parameter is the thread's number.
        let store = 0xb900_0000 | 8 << 10 | 27 << 5;
        let parameter = program.0.iter().rposition(|&word| word == store | 10).unwrap();
        program.0[parameter] = store | 21;
        program.answer(1, 8).compare(1, 21);
        let failed = program.hole(waits::NOT_EQUAL);
        program.answer(0, 3).svc(0x16);
        let kept = program.hole(if_not_zero(0));
        program.add_shared(SHARED, 1);
        program.fill(failed);
        program.fill(kept);
        program.rounds(again, 20);
        program.fill(skip);
        program.prepare().start_all(&mut random, |_| entry, 12);
        save_shared(&mut program, SHARED);
        program.svc(7);
        let desks = Desks::default();
        let late = desks.late.clone();
        let what = format!("seed {seed}");
        assert_eq!(ends_with(Test::with(&program, true, Box::new(desks)), &what), [240]);
        assert_eq!(late.load(Ordering::Relaxed), 240);
    }
}

#[test]
fn others_go_on_while_an_answer_is_made() {
    let mut program = Program::new();
    let skip = program.hole(B);
    // On the same core, and less urgent.
    let entry = thread(&mut program);
    program.word(0xd53b_d07b).connect().send(24, &cmif(14, 0)).svc(0xa);
    program.fill(skip);
    program.prepare().connect();
    start(&mut program, entry, 0, 50, 0);
    program.send(24, &cmif(13, 0)).save(0).answer(1, 6).save(1).svc(7);
    let got = ends_with(Test::with(&program, true, Box::<Desks>::default()), "later");
    assert_eq!(got, [0, 0]);
}

#[test]
fn a_panic_in_later_work_stops_the_machine() {
    let mut program = Program::new();
    program.prepare().connect().send(24, &cmif(15, 0)).svc(7);
    let mut test = Test::with(&program, true, Box::<Desks>::default());
    let why = "the work for a service's answer panicked".to_owned();
    assert_eq!(test.run(), Some(Stopped::Crashed(why)));
}
