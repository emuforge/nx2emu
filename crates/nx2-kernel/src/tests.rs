//! Small programs of our own, which make system calls and store what they get.

mod messages;
mod waits;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nx2_cpu::Interpreter;
use nx2_formats::{File, FileTree, Title};
use nx2_mem::PhysicalMemory;
use nx2_types::{Clock, ResultCode, VAddr};

use crate::ipc::{KernelCalls, Services, Session};
use crate::memory::{APPLICATION_POOL, CODE_START};
use crate::results::*;
use crate::{Config, Kernel, MEMORY_SIZE, State, Stopped};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// Where programs put what they get: the module's variables.
const RESULTS: u64 = CODE_START + 0x2000;
/// Zeros behind the results.
const BSS: u64 = CODE_START + 0x3000;
const MODULE: u64 = 0x5000;
const STACK: u64 = MIB;
const RESOURCE: u64 = 32 * MIB;

struct Time(Instant);
impl Clock for Time {
    fn ticks(&self) -> u64 {
        self.0.elapsed().as_nanos() as u64 / 32
    }
    fn unix_seconds(&self) -> i64 {
        1_000_000_000
    }
}

struct NoServices;
impl Services for NoServices {
    fn connect(
        &mut self,
        _: &str,
        _: &mut dyn KernelCalls,
    ) -> std::result::Result<Box<dyn Session>, ResultCode> {
        Err(NOT_IMPLEMENTED)
    }
}

/// A program: A64 instructions.
#[derive(Default)]
struct Program(Vec<u32>);

impl Program {
    /// It stores through X28.
    fn new() -> Self {
        let mut this = Self::default();
        this.set(28, RESULTS);
        this
    }
    fn word(&mut self, word: u32) -> &mut Self {
        self.0.push(word);
        self
    }
    /// The address of the next instruction.
    fn here(&self) -> u64 {
        CODE_START + self.0.len() as u64 * 4
    }
    /// Sets a register to a number, in four instructions.
    fn set(&mut self, register: u32, value: u64) -> &mut Self {
        for part in 0..4 {
            let keep = if part == 0 { 0xd280_0000 } else { 0xf280_0000 };
            let bits = (value >> (part * 16)) as u32 & 0xffff;
            self.word(keep | part << 21 | bits << 5 | register);
        }
        self
    }
    /// `MOV Xto, Xfrom`.
    fn copy(&mut self, to: u32, from: u32) -> &mut Self {
        self.word(0xaa00_03e0 | from << 16 | to)
    }
    /// `STR Xn, [X28], #8`: the next result.
    fn save(&mut self, register: u32) -> &mut Self {
        self.word(0xf800_8780 | register)
    }
    /// `LDR Xto, [Xfrom]`.
    fn load(&mut self, to: u32, from: u32) -> &mut Self {
        self.word(0xf940_0000 | from << 5 | to)
    }
    /// `STR Xvalue, [Xat]`.
    fn store(&mut self, value: u32, at: u32) -> &mut Self {
        self.word(0xf900_0000 | at << 5 | value)
    }
    fn svc(&mut self, number: u32) -> &mut Self {
        self.word(0xd400_0001 | number << 5)
    }
    /// Sets X0 and on, and makes the call.
    fn call(&mut self, number: u32, arguments: &[u64]) -> &mut Self {
        for (register, &value) in arguments.iter().enumerate() {
            self.set(register as u32, value);
        }
        self.svc(number)
    }
    /// `CBZ Xn` back to an address.
    fn back_while_zero(&mut self, register: u32, to: u64) -> &mut Self {
        let offset = (to.wrapping_sub(self.here()) >> 2) as u32 & 0x7_ffff;
        self.word(0xb400_0000 | offset << 5 | register)
    }
}

fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
    bytes[at..at + value.len()].copy_from_slice(value);
}

fn title(program: &Program) -> Title {
    let word = |bytes: &mut [u8], at: usize, value: u32| put(bytes, at, &value.to_le_bytes());
    let mut npdm = vec![0; 0x440];
    put(&mut npdm, 0, b"META");
    // 64 bits with 39 bits of addresses, priority 44, core 0.
    put(&mut npdm, 0xc, &[0x37, 0, 44, 0]);
    let (acid, aci) = (0x80, 0x3c0);
    for (at, value) in [(0x14, RESOURCE as u32), (0x1c, STACK as u32), (0x70, 0x3c0), (0x78, 0x80)]
    {
        word(&mut npdm, at, value);
    }
    put(&mut npdm, acid + 0x300, b"ACID");
    put(&mut npdm, aci, b"ACI0");
    word(&mut npdm, aci + 0x10, 0x1234);
    for (at, value) in [(0x20, 0x40), (0x24, 0x1c), (0x28, 0x5c), (0x30, 0x60), (0x34, 4)] {
        word(&mut npdm, aci + at, value);
    }
    // Priorities 28 to 59 on cores 0 to 5.
    word(&mut npdm, aci + 0x60, 5 << 24 | 28 << 10 | 59 << 4 | 0b0111);

    // Code, constants and variables, a page each, and two pages of zeros.
    let mut nso = vec![0; 0x100 + 0x3000];
    put(&mut nso, 0, b"NSO0");
    for (i, offset) in [0, 0x1000, 0x2000].into_iter().enumerate() {
        let header = [0x100 + offset, offset, 0x1000, if i == 2 { 0x2000 } else { 0 }];
        for (n, value) in header.into_iter().enumerate() {
            word(&mut nso, 0x10 + i * 0x10 + n * 4, value);
        }
        word(&mut nso, 0x60 + i * 4, 0x1000);
    }
    assert!(program.0.len() <= 0x400, "the program is longer than its page");
    for (i, &instruction) in program.0.iter().enumerate() {
        word(&mut nso, 0x100 + i * 4, instruction);
    }
    let file = |bytes: Vec<u8>| Arc::new(bytes) as File;
    let exefs = [("main.npdm".to_owned(), file(npdm)), ("rtld".to_owned(), file(nso))];
    Title {
        program_id: 0x1234,
        version: 0,
        name: String::new(),
        publisher: String::new(),
        display_version: String::new(),
        exefs: FileTree(exefs.into()),
        romfs: FileTree(BTreeMap::new()),
        program_romfs: BTreeMap::new(),
        control: FileTree(BTreeMap::new()),
    }
}

struct Test {
    kernel: Kernel,
    log: Arc<Mutex<Vec<String>>>,
}

impl Test {
    fn new(program: &Program, strict: bool) -> Self {
        Self::with(program, strict, Box::new(NoServices))
    }

    fn with(program: &Program, strict: bool, services: Box<dyn Services>) -> Self {
        let log = Arc::new(Mutex::new(Vec::new()));
        let lines = log.clone();
        let mut kernel = Kernel::new(Config {
            memory: PhysicalMemory::new(MEMORY_SIZE),
            cpu: Box::new(|space, clock| Box::new(Interpreter::new(space.clone(), clock))),
            services,
            clock: Arc::new(Time(Instant::now())),
            strict,
            trace: Some(Box::new(move |line| lines.lock().unwrap().push(line.to_owned()))),
        });
        kernel.load(&title(program)).unwrap();
        Self { kernel, log }
    }

    fn run(&mut self) -> Option<Stopped> {
        self.kernel.run(&AtomicBool::new(false))
    }

    /// The first `N` results.
    fn results<const N: usize>(&self) -> [u64; N] {
        let State::Loaded(machine) = &self.kernel.state else { panic!("nothing is loaded") };
        let space = machine.lock().unwrap().process.memory.space.clone();
        std::array::from_fn(|n| space.read(VAddr(RESULTS + n as u64 * 8)).unwrap())
    }
}

/// Runs a program that ends by itself, and gives its results.
fn results<const N: usize>(program: &mut Program) -> [u64; N] {
    let mut test = Test::new(program.svc(7), true);
    assert_eq!(test.run(), Some(Stopped::Exited), "{:#?}", test.log.lock().unwrap());
    test.results()
}

/// What `GetInfo` says of the process, for each number.
fn info<const N: usize>(program: &mut Program, kinds: [u64; N]) -> &mut Program {
    for kind in kinds {
        program.call(0x29, &[0, kind, 0xffff_8001, 0]).save(1);
    }
    program
}

#[test]
fn a_program_starts_with_its_thread_stack_and_storage() {
    let mut program = Program::new();
    program.save(0).save(1);
    // MOV X2, SP and MRS X3, TPIDRRO_EL0; the thread's handle is at 0x110 there: LDR W4, [X3, #0x110].
    program.word(0x9100_03e2).word(0xd53b_d063).word(0xb941_1064).save(2).save(3).save(4);
    program.copy(1, 1).svc(0x25).save(1);
    // Priority and cores of the thread itself.
    program.call(0xc, &[0, 0xffff_8000]).save(1);
    program.call(0xe, &[0, 0, 0xffff_8000]).save(1).save(2);
    program.svc(0x10).save(0);
    info(&mut program, [14, 15]);
    let [zero, handle, stack, storage, stored, _, priority, ideal, cores, core, start, size] =
        results(&mut program);
    assert_eq!((zero, handle), (0, stored));
    assert_ne!(handle, 0);
    assert_eq!((priority, ideal, cores, core), (44, 0, 1, 0));
    assert!((start + STACK..=start + size).contains(&stack));
    assert_eq!(storage % 0x200, 0);
}

#[test]
fn a_program_learns_its_memory() {
    let mut program = Program::new();
    info(&mut program, [6, 7, 21, 22, 16, 5, 3, 2, 29, 30, 33, 0, 23]);
    program.call(1, &[0, 4 * GIB]).save(1);
    info(&mut program, [4, 6, 7]);
    let all = results::<17>(&mut program);
    let used = MODULE + STACK;
    assert_eq!(
        all[..5],
        [APPLICATION_POOL, used + RESOURCE, APPLICATION_POOL - RESOURCE, used, RESOURCE]
    );
    assert_eq!(all[5..7], [16 * GIB, 64 * GIB]);
    assert_eq!(all[8..10], [all[7] + 32 * GIB, 32 * GIB]);
    assert_eq!(all[10..13], [0x1000, 0x3f, 1]);
    // The heap is where its region begins.
    assert_eq!(all[13], all[14]);
    assert_eq!(all[15..], [APPLICATION_POOL, used + RESOURCE + 4 * GIB]);
}

/// Asks for the block at an address, and stores its start, size, state with attribute, and permission.
fn query(program: &mut Program, at: u64) {
    program.call(6, &[BSS, 0, at]).set(9, BSS);
    for _ in 0..4 {
        // LDR X10, [X9], #8.
        program.word(0xf840_852a).save(10);
    }
}

#[test]
fn memory_is_asked_for_and_changed() {
    let heap = first_info(4);
    let mut program = Program::new();
    program.call(1, &[0, 4 * MIB]).save(0);
    program.call(2, &[heap + 0x1000, 0x1000, 1]).save(0);
    program.call(3, &[heap + 0x3000, 0x1000, 8, 8]).save(0);
    program.call(0x80, &[heap + 0x4000, 0x1000, 32, 32]).save(0);
    for at in [CODE_START, heap, heap + 0x1000, heap + 0x3000, heap + 0x4000, 1 << 39] {
        query(&mut program, at);
    }
    let all = results::<28>(&mut program);
    assert_eq!(all[..4], [0; 4]);
    let state = |state: u64, attribute: u64| state | attribute << 32;
    assert_eq!(all[4..8], [CODE_START, 0x1000, state(3, 0), 5]);
    assert_eq!(all[8..12], [heap, 0x1000, state(5, 0), 3]);
    assert_eq!(all[12..16], [heap + 0x1000, 0x1000, state(5, 0), 1]);
    assert_eq!(all[16..20], [heap + 0x3000, 0x1000, state(5, 8), 3]);
    assert_eq!(all[20..24], [heap + 0x4000, 0x1000, state(5, 32), 3]);
    assert_eq!(all[24..], [1 << 39, (1u64 << 39).wrapping_neg(), state(0x10, 0), 0]);
}

/// A number of `GetInfo`. The regions are at the same place in each run.
fn first_info(kind: u64) -> u64 {
    results::<1>(info(&mut Program::new(), [kind]))[0]
}

#[test]
fn memory_moves_to_a_stack_and_back() {
    let (heap, stack) = (first_info(4), first_info(14) + GIB);
    let mut program = Program::new();
    program.call(1, &[0, 2 * MIB]);
    program.set(1, heap + 0x2000).set(2, 0x1234).store(2, 1);
    program.call(4, &[stack, heap + 0x2000, 0x1000]).save(0);
    program.set(1, stack).load(2, 1).save(2).set(2, 0x5678).store(2, 1);
    // The source is locked: it cannot be mapped twice, and the heap cannot shrink below it.
    program.call(4, &[stack + 0x1000, heap + 0x2000, 0x1000]).save(0);
    program.call(1, &[0, 0]).save(0);
    program.call(5, &[stack, heap + 0x2000, 0x1000]).save(0);
    program.set(1, heap + 0x2000).load(2, 1).save(2);
    program.call(1, &[0, 0]).save(0);
    let locked = u64::from(INVALID_CURRENT_MEMORY.0);
    assert_eq!(results(&mut program), [0, 0x1234, locked, locked, 0, 0x5678, 0]);
}

#[test]
fn a_program_places_memory_itself() {
    let place = first_info(29);
    let mut program = Program::new();
    program.call(0x2c, &[place + 0x1000, 0x1000]).save(0);
    program.set(1, place + 0x1000).set(2, 7).store(2, 1);
    // What is there already stays.
    program.call(0x2c, &[place, 0x4000]).save(0);
    program.set(1, place + 0x1000).load(2, 1).save(2);
    info(&mut program, [22]);
    program.call(0x2d, &[place, 0x4000]).save(0);
    info(&mut program, [22]);
    program.call(0x2c, &[place, 0x4000]).save(0);
    program.set(1, place + 0x1000).load(2, 1).save(2);
    program.call(0x2c, &[CODE_START, 0x1000]).save(0);
    let used = MODULE + STACK;
    let outside = u64::from(INVALID_MEMORY_REGION.0);
    assert_eq!(results(&mut program), [0, 0, 7, used + 0x4000, 0, used, 0, 0, outside]);
}

#[test]
fn wrong_arguments_are_refused() {
    let calls: [(u32, &[u64], ResultCode); 18] = [
        (1, &[0, 0x1000], INVALID_SIZE),
        (1, &[0, 32 * GIB], OUT_OF_MEMORY),
        (1, &[0, 12 * GIB], LIMIT_REACHED),
        (2, &[RESULTS + 1, 0x1000, 1], INVALID_ADDRESS),
        (2, &[RESULTS, 0, 1], INVALID_SIZE),
        (2, &[RESULTS, 0x1000, 5], INVALID_NEW_PERMISSION),
        (2, &[CODE_START, 0x1000, 3], INVALID_CURRENT_MEMORY),
        (3, &[RESULTS, 0x1000, 0, 8], INVALID_COMBINATION),
        (3, &[RESULTS, 0x1000, 32, 32], INVALID_COMBINATION),
        (3, &[RESULTS, u64::MAX - 0xfff, 8, 8], INVALID_CURRENT_MEMORY),
        (6, &[1 << 38, 0, 0], INVALID_POINTER),
        (8, &[0, CODE_START, 0, 0, 44, 6 + 6], INVALID_CORE),
        (8, &[0, CODE_START, 0, 0, 2, 0], INVALID_PRIORITY),
        (9, &[0x1234], INVALID_HANDLE),
        (9, &[0xffff_8000], INVALID_STATE),
        (0xf, &[0xffff_8000, 1, 1], INVALID_COMBINATION),
        (0x16, &[0], INVALID_HANDLE),
        (0x29, &[0, 6, 0xffff_8001, 1], INVALID_ENUM_VALUE),
    ];
    let mut program = Program::new();
    for (number, arguments, _) in calls {
        program.call(number, arguments).save(0);
    }
    let all = results::<18>(&mut program);
    for ((number, arguments, error), got) in calls.into_iter().zip(all) {
        assert_eq!(got, error.0.into(), "{number:#x} {arguments:x?}");
    }
}

#[test]
fn an_unknown_call_is_told_once_and_ends_a_strict_run() {
    for (number, arguments, what) in [
        (0x7e, vec![], "system call 0x7e (no name is known)"),
        (0x7f, vec![], "system call 0x7f (CallSecureMonitor)"),
        (0x29, vec![0, 99, 0xffff_8001, 0], "GetInfo 99 (handle 0xffff8001, 0x0)"),
    ] {
        let mut program = Program::new();
        program.call(number, &arguments).save(0).call(number, &arguments).save(0).svc(7);
        assert_eq!(Test::new(&program, true).run(), Some(Stopped::Unknown(what.into())));
        let mut test = Test::new(&program, false);
        assert_eq!(test.run(), Some(Stopped::Exited));
        assert!(test.results::<2>().iter().all(|&result| result != 0));
        let line = format!("not known: {what}");
        assert_eq!(test.log.lock().unwrap().iter().filter(|its| **its == line).count(), 1);
    }
}

#[test]
fn a_crash_says_what_and_where() {
    let crash = |program: &mut Program| match Test::new(program.svc(7), true).run() {
        Some(Stopped::Crashed(why)) => why,
        other => panic!("{other:?}"),
    };
    let why = crash(Program::new().set(1, 0x10).load(2, 1));
    assert_eq!(why, "Read at 0x10, thread 1 at rtld+0x20, called from 0x0");
    assert!(crash(Program::new().word(0)).starts_with("instruction 00000000, thread 1"));
    assert!(crash(Program::new().set(2, CODE_START).store(1, 2)).starts_with("Write at"));
    let mut program = Program::new();
    program.set(1, 0x1a80a).set(2, RESULTS).store(1, 2);
    let why = crash(program.call(0x26, &[2, RESULTS, 4]));
    assert!(
        why.starts_with(&format!(
            "break (2, {RESULTS:#x}, 0x4, result 0x1a80a), thread 1 at rtld+"
        )),
        "{why}"
    );
    // Break dumps registers, HOS result decode, payload bytes/text, backtrace, modules, and threads.
    let mut program = Program::new();
    program.set(1, u64::from_le_bytes(*b"boom!\0\0\0")).set(2, RESULTS).store(1, 2);
    program.call(0x26, &[0, RESULTS, 8]).svc(7);
    let mut test = Test::new(&program, true);
    assert!(matches!(test.run(), Some(Stopped::Crashed(why)) if why.starts_with("panic (0,")));
    let dump = test
        .log
        .lock()
        .unwrap()
        .iter()
        .find(|line| line.starts_with("=== guest break:"))
        .cloned()
        .expect("break dump logged");
    assert!(dump.contains("thread t1"), "{dump}");
    assert!(dump.contains("registers:"), "{dump}");
    assert!(dump.contains("backtrace (fp chain):"), "{dump}");
    assert!(dump.contains("payload text: \"boom!\""), "{dump}");
    assert!(dump.contains("modules:"), "{dump}");
    assert!(dump.contains("threads:"), "{dump}");
    // One that only tells something goes on.
    results::<1>(Program::new().call(0x26, &[0x8000_0003, 0, 0]));
}

#[test]
fn the_games_messages_are_in_the_trace() {
    let mut program = Program::new();
    program.set(1, RESULTS).set(2, u64::from_le_bytes(*b"hello  \n")).store(2, 1);
    program.call(0x27, &[RESULTS, 8]).svc(7);
    let mut test = Test::new(&program, true);
    test.run();
    let log = test.log.lock().unwrap();
    assert_eq!(log[0], "the game says: hello");
    assert!(
        log[1].starts_with("t1 rtld+0x54 OutputDebugString(0x80002000, 0x8) = 0x0"),
        "{}",
        log[1]
    );
}

/// Makes a thread, whose handle is stored at `BSS` + `slot` * 8, and starts it.
fn start(program: &mut Program, entry: u64, slot: u64, priority: u64, core: u64) {
    program.call(8, &[0, entry, slot, 0, priority, core]);
    program.set(9, BSS + slot * 8).store(1, 9).copy(0, 1).svc(9);
}

#[test]
fn a_thread_reads_how_long_it_ran_without_a_call() {
    let mut program = Program::new();
    let in_storage = |program: &mut Program| {
        // MRS X3, TPIDRRO_EL0; MRS X5, CNTPCT_EL0; LDR X4, [X3, #0x108]; ADD X4, X4, X5.
        program.word(0xd53b_d063).word(0xd53b_e025).word(0xf940_8464).word(0x8b05_0084).save(4);
    };
    let asked = |program: &mut Program| {
        program.call(0x29, &[0, 25, 0xffff_8000, u64::MAX]).save(1);
    };
    in_storage(&mut program);
    asked(&mut program);
    program.call(0xb, &[1_000_000]);
    asked(&mut program);
    in_storage(&mut program);
    asked(&mut program);
    let all = results::<5>(&mut program);
    assert!(all.is_sorted(), "{all:?}");
}

#[test]
fn the_developer_sees_what_threads_wait_for() {
    let mut program = Program::new();
    let skip = program.0.len();
    program.word(0);
    // WaitForAddress for 0 at BSS + 0x80, with one frame: its caller is 0x1234, and there is none before.
    let entry = program.here();
    program.set(29, BSS + 0x90).set(0, 0).set(1, 0x1234).word(0xa900_07a0).set(30, 0);
    program.call(0x34, &[BSS + 0x80, 2, 0, u64::MAX]);
    program.0[skip] = 0x1400_0000 | (program.0.len() - skip) as u32;
    start(&mut program, entry, 0, 30, 0);
    let mut test = Test::new(program.svc(7), true);
    assert_eq!(test.run(), Some(Stopped::Exited));
    let text = test.kernel.threads();
    let waits = format!("t2 priority 30 core 0, ran 0 ms: waits for the address {:#x}", BSS + 0x80);
    assert!(text.contains(&waits), "{text}");
    assert!(text.lines().any(|line| line.ends_with(" < 0x1234")), "{text}");
}

#[test]
fn a_new_thread_rounds_as_the_one_that_made_it() {
    let mut program = Program::new();
    let skip = program.0.len();
    program.word(0);
    let entry = program.here();
    // MRS X1, FPCR and MRS X2, FPSR.
    program.set(28, RESULTS).word(0xd53b_4401).word(0xd53b_4422).save(1).save(2).svc(0xa);
    program.0[skip] = 0x1400_0000 | (program.0.len() - skip) as u32;
    // MSR FPCR, X1 and MSR FPSR, X2.
    program.set(1, 0x0100_0000).set(2, 0x10).word(0xd51b_4401).word(0xd51b_4422);
    start(&mut program, entry, 0, 44, 1);
    // Until the thread ends: WaitSynchronization for the handle at BSS.
    program.call(0x18, &[0, BSS, 1, u64::MAX]);
    assert_eq!(results(&mut program), [0x0100_0000, 0x10]);
}

#[test]
fn threads_run_on_all_cores_and_are_waited_for() {
    let mut program = Program::new();
    // The threads: each sleeps for a millisecond, and stores its core and one more at RESULTS + its number * 8.
    let skip = program.0.len();
    program.word(0);
    let entry = program.here();
    program.copy(19, 0).call(0xb, &[1_000_000]).svc(0x10);
    // ADD X0, X0, #1; ADD X28, X28, X19, LSL #3.
    program.set(28, RESULTS).word(0x9100_0400).word(0x8b13_0f9c).save(0).svc(0xa);
    program.0[skip] = 0x1400_0000 | (program.0.len() - skip) as u32;
    for core in 0..6 {
        start(&mut program, entry, core, 40 + core, core);
    }
    for core in 0..6 {
        let again = program.here();
        program.call(0xb, &[100_000]).set(9, RESULTS + core * 8).load(10, 9);
        program.back_while_zero(10, again);
    }
    program.call(0xb, &[50_000_000]);
    program.set(28, RESULTS + 48);
    info(&mut program, [24]);
    // A handle outlives its thread.
    program.set(9, BSS).load(1, 9).svc(0x25).save(0);
    program.load(0, 9).svc(0x16).save(0);
    assert_eq!(results(&mut program), [1, 2, 3, 4, 5, 6, 799, 0, 0]);
}

#[test]
fn the_more_urgent_thread_runs_first() {
    let mut program = Program::new();
    let skip = program.0.len();
    program.word(0);
    // A thread stores its number as the next result: X28 is shared through BSS + 0x100.
    let entry = program.here();
    program.set(9, BSS + 0x100).load(28, 9).save(0).store(28, 9).svc(0xa);
    program.0[skip] = 0x1400_0000 | (program.0.len() - skip) as u32;
    program.set(9, BSS + 0x100).set(10, RESULTS).store(10, 9);
    // All are on core 0. Those with a priority below 44 run at once, and the others when this one sleeps or yields.
    for (number, priority) in [(1, 50), (2, 45), (3, 45), (4, 40), (5, 44)] {
        start(&mut program, entry, number, priority, 0);
    }
    program.call(0xb, &[0]);
    let next = |program: &mut Program, number| {
        program.set(9, BSS + 0x100).load(28, 9).set(0, number).save(0).store(28, 9);
    };
    next(&mut program, 9);
    program.call(0xb, &[50_000_000]);
    next(&mut program, 10);
    assert_eq!(results(&mut program), [4, 5, 9, 2, 3, 1, 10]);
}

#[test]
fn a_thread_moves_to_another_core() {
    let mut program = Program::new();
    for (core, cores) in [(3, 0b1000), (-1i32 as u32 as u64, 0b110), (-3i32 as u32 as u64, 0b111)] {
        program.call(0xf, &[0xffff_8000, core, cores]).save(0).svc(0x10).save(0);
    }
    program.call(0xe, &[0, 0, 0xffff_8000]).save(1).save(2);
    let [first, on_3, second, on_2, third, still_2, ideal, cores] = results(&mut program);
    assert_eq!((first, on_3), (0, 3));
    assert_eq!((second, on_2), (0, 2));
    assert_eq!((third, still_2), (0, 2));
    assert_eq!((ideal, cores), (u32::MAX.into(), 0b111));
}

#[test]
fn a_machine_stops_when_asked_and_goes_on() {
    let mut program = Program::new();
    let again = program.here();
    // Counts at BSS until RESULTS has a number.
    program.set(9, BSS).load(10, 9).word(0x9100_054a).store(10, 9);
    program.set(9, RESULTS).load(10, 9).back_while_zero(10, again).svc(7);
    let mut test = Test::new(&program, true);
    let State::Loaded(machine) = &test.kernel.state else { panic!() };
    let space = machine.lock().unwrap().process.memory.space.clone();
    let mut last = 0;
    for _ in 0..3 {
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // A machine that does not go on would never count.
                let start = Instant::now();
                while space.read::<u64>(VAddr(BSS)).unwrap() == last
                    && start.elapsed() < Duration::from_secs(20)
                {
                    std::thread::sleep(Duration::from_millis(1));
                }
                stop.store(true, Ordering::Relaxed);
            });
            assert_eq!(test.kernel.run(&stop), None);
        });
        let count = space.read::<u64>(VAddr(BSS)).unwrap();
        assert!(count > last);
        last = count;
    }
    space.write(VAddr(RESULTS), 1u64).unwrap();
    assert_eq!(test.run(), Some(Stopped::Exited));
}
/// Many threads that sleep, give way, move and change their priority: none is lost, and none runs twice at once.
#[test]
fn no_thread_is_lost() {
    for seed in 0..12u64 {
        let mut random = seed;
        let mut next = |below: u64| {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (random >> 33) % below
        };
        let mut program = Program::new();
        let skip = program.0.len();
        program.word(0);
        let entry = program.here();
        // X19 is the thread's number. It counts its rounds in X20, and at BSS + 0x200 + number * 8 too.
        program.copy(19, 0).set(20, 0);
        program.set(21, BSS + 0x200).word(0x8b13_0eb5);
        let again = program.here();
        for _ in 0..12 {
            match next(6) {
                0 => program.call(0xb, &[next(200_000) + 1]),
                kind @ 1..4 => program.call(0xb, &[1u64.wrapping_sub(kind)]),
                4 => program.call(0xd, &[0xffff_8000, 28 + next(32)]),
                _ => program.call(0xf, &[0xffff_8000, u32::MAX.into(), next(63) + 1]),
            };
        }
        // ADD X20, X20, #1; LDR X10, [X21]; ADD X10, X10, #1; STR X10, [X21]; SUB X10, X20, #10; CBNZ X10.
        program.word(0x9100_0694).load(10, 21).word(0x9100_054a).store(10, 21).word(0xd100_2a8a);
        let offset = (again.wrapping_sub(program.here()) >> 2) as u32 & 0x7_ffff;
        program.word(0xb500_000a | offset << 5).svc(0xa);
        program.0[skip] = 0x1400_0000 | (program.0.len() - skip) as u32;
        // The first thread is the most urgent, so that it is not kept from its work.
        program.call(0xd, &[0xffff_8000, 28]);
        // Starts the threads 0 to 29, with X22 as the number.
        program.set(22, 0);
        let another = program.here();
        program.set(1, entry).set(3, 0).set(4, 40).set(5, 2);
        program.copy(2, 22).svc(8).copy(0, 1).svc(9);
        // ADD X22, X22, #1; SUB X10, X22, #30; CBNZ X10.
        program.word(0x9100_06d6).word(0xd100_7aca);
        let offset = (another.wrapping_sub(program.here()) >> 2) as u32 & 0x7_ffff;
        program.word(0xb500_000a | offset << 5);
        // Until only this thread is left: SUB X10, X1, #799.
        let wait = program.here();
        program.call(0xb, &[300_000]).call(0x29, &[0, 24, 0xffff_8001, 0]).word(0xd10c_7c2a);
        let offset = (wait.wrapping_sub(program.here()) >> 2) as u32 & 0x7_ffff;
        program.word(0xb500_000a | offset << 5);
        for number in 0..30 {
            program.set(9, BSS + 0x200 + number * 8).load(10, 9).save(10);
        }
        program.svc(7);
        let mut test = Test::new(&program, true);
        let (stop, start) = (AtomicBool::new(false), Instant::now());
        let ended = AtomicBool::new(false);
        let why = std::thread::scope(|scope| {
            scope.spawn(|| {
                while !ended.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(20) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                stop.store(true, Ordering::Relaxed);
            });
            let why = test.kernel.run(&stop);
            ended.store(true, Ordering::Relaxed);
            why
        });
        assert_eq!(why, Some(Stopped::Exited), "seed {seed}");
        assert_eq!(test.results(), [10; 30], "seed {seed}");
    }
}

#[test]
fn resource_limits_remote_memory_and_extra_svcs_work() {
    let heap = first_info(4);
    let aslr = first_info(12);
    let mut program = Program::new();
    // GetInfo(31) remote memory size, GetInfo(19, 1) max pid, GetInfo(65000, 0) kernel version.
    program.call(0x29, &[0, 31, 0xffff_8001, 0]).save(1);
    program.call(0x29, &[0, 19, 0, 1]).save(1);
    program.call(0x29, &[0, 65000, 0, 0]).save(1);
    // Resource limit handle via GetInfo(9), then SVCs 0x30, 0x31, 0x37 for PhysicalMemory (0) and ThreadCount (1).
    program.call(0x29, &[0, 9, 0, 0]).copy(19, 1);
    program.set(2, 0).copy(1, 19).svc(0x30).save(0).save(1);
    program.set(2, 1).copy(1, 19).svc(0x31).save(0).save(1);
    program.set(2, 1).copy(1, 19).svc(0x37).save(0).save(1);
    // Allocate 2 MiB heap, then test CreateCodeMemory (0x4b) + ControlCodeMemory (0x4c).
    program.call(1, &[0, 2 * MIB]);
    program.call(0x4b, &[0, heap, 0x1000]).save(0).copy(20, 1);
    // Map (0) RW at aslr + 0x20000, then MapToOwner (1) RX at aslr + 0x30000, then Unmap (2), UnmapFromOwner (3).
    let map_rw = aslr + 0x20000;
    let map_rx = aslr + 0x30000;
    program.copy(0, 20).set(1, 0).set(2, map_rw).set(3, 0x1000).set(4, 3).svc(0x4c).save(0);
    program.copy(0, 20).set(1, 1).set(2, map_rx).set(3, 0x1000).set(4, 5).svc(0x4c).save(0);
    program.copy(0, 20).set(1, 2).set(2, map_rw).set(3, 0x1000).set(4, 0).svc(0x4c).save(0);
    program.copy(0, 20).set(1, 3).set(2, map_rx).set(3, 0x1000).set(4, 0).svc(0x4c).save(0);
    program.copy(0, 20).svc(0x16).save(0);
    // CreateSharedMemory (0x50) + MapSharedMemory (0x13) + UnmapSharedMemory (0x14) + CloseHandle.
    program.call(0x50, &[0, 0x1000, 3, 3]).save(0).copy(21, 1);
    program.copy(0, 21).set(1, map_rw).set(2, 0x1000).set(3, 3).svc(0x13).save(0);
    program.copy(0, 21).set(1, map_rw).set(2, 0x1000).svc(0x14).save(0);
    program.copy(0, 21).svc(0x16).save(0);
    // CreateTransferMemory (0x15) + MapTransferMemory (0x51) + UnmapTransferMemory (0x52) + CloseHandle.
    program.call(0x15, &[0, heap + 0x1000, 0x1000, 1]).save(0).copy(22, 1);
    program.copy(0, 22).set(1, map_rw).set(2, 0x1000).set(3, 3).svc(0x51).save(0);
    program.copy(0, 22).set(1, map_rw).set(2, 0x1000).svc(0x52).save(0);
    program.copy(0, 22).svc(0x16).save(0);
    // MapProcessCodeMemory (0x77) + SetProcessMemoryPermission (0x73) + QueryProcessMemory (0x76) + UnmapProcessCodeMemory (0x78).
    program.call(0x77, &[0xffff_8001, map_rx, heap + 0x2000, 0x1000]).save(0);
    program.call(0x73, &[0xffff_8001, map_rx, 0x1000, 5]).save(0);
    program.call(0x76, &[BSS, 0, 0xffff_8001, map_rx]).save(0);
    program.call(0x78, &[0xffff_8001, map_rx, heap + 0x2000, 0x1000]).save(0);
    let all = results::<27>(&mut program);
    assert_eq!(all[0], crate::memory::REMOTE_MEMORY_SIZE);
    assert_eq!(all[1], 64);
    assert_eq!(all[2], 19 << 4);
    assert_eq!(all[3], 0);
    assert_eq!(all[4], APPLICATION_POOL);
    assert_eq!(all[5..9], [0, 1, 0, 1]);
    assert_eq!(all[9..27], [0; 18]);
}

#[test]
fn thread_activity_pauses_resumes_and_reads_context() {
    let mut program = Program::new();
    let skip = program.0.len();
    program.word(0);
    // Worker thread sets X19 = 0x11223344 and loops until BSS + 0x400 becomes non-zero.
    let entry = program.here();
    program.set(19, 0x1122_3344);
    let spin = program.here();
    program.call(0xb, &[100_000]).set(9, BSS + 0x400).load(10, 9);
    program.back_while_zero(10, spin).svc(0xa);
    program.0[skip] = 0x1400_0000 | (program.0.len() - skip) as u32;

    // Start worker on core 1, sleep briefly so X19 is set, pause it (0x32), read context (0x33) into BSS + 0x500.
    start(&mut program, entry, 0, 44, 1);
    program.call(0xb, &[2_000_000]);
    program.set(9, BSS).load(20, 9); // X20 = worker handle
    program.copy(0, 20).set(1, 1).svc(0x32).save(0); // Pause
    program.set(0, BSS + 0x500).copy(1, 20).svc(0x33).save(0); // GetThreadContext3
    // Read saved X19 at offset 19 * 8 = 0x98 in ThreadContext.
    program.set(9, BSS + 0x500 + 19 * 8).load(10, 9).save(10);
    // Signal worker to exit, resume it (0x32 activity=0), and wait for it to finish.
    program.set(9, BSS + 0x400).set(10, 1).store(10, 9);
    program.copy(0, 20).set(1, 0).svc(0x32).save(0); // Resume
    program.call(0x18, &[0, BSS, 1, u64::MAX]).save(0);
    let [pause_rc, ctx_rc, saved_x19, resume_rc, wait_rc] = results::<5>(&mut program);
    assert_eq!((pause_rc, ctx_rc, saved_x19, resume_rc, wait_rc), (0, 0, 0x1122_3344, 0, 0));
}
