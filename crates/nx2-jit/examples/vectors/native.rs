//! Runs one instruction on the host's own processor: all registers are loaded, the instruction runs, and they are stored.

#[cfg(not(target_vendor = "apple"))]
use std::arch::asm;
use std::arch::global_asm;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use std::collections::BTreeMap;

use nx2_cpu::{Op, decode};

use super::litmus::{self, Litmus};
use super::{CODE, Case, DATA, DONE, FAULT, PAGE, STATE, State, UNDEFINED, header, write_record};

/// Extensions of the processor, as macOS names them after `hw.optional.arm.`. Those from FEAT_FP16 on are only written
/// down with the results.
const FEATURES: [&str; 26] = [
    "FEAT_CRC32",
    "FEAT_LSE",
    "FEAT_RDM",
    "FEAT_DotProd",
    "FEAT_FlagM",
    "FEAT_FlagM2",
    "FEAT_LRCPC",
    "FEAT_SB",
    "FEAT_DPB",
    "FEAT_DPB2",
    "FEAT_PAuth",
    "FEAT_MTE",
    "FEAT_AES",
    "FEAT_PMULL",
    "FEAT_SHA1",
    "FEAT_SHA256",
    "FEAT_FP16",
    "FEAT_LSE2",
    "FEAT_LRCPC2",
    "FEAT_AFP",
    "FEAT_FPAC",
    "FEAT_PAuth2",
    "FEAT_SHA512",
    "FEAT_SHA3",
    "FEAT_FCMA",
    "FEAT_BTI",
];

/// The extension that an instruction belongs to, or an empty name.
fn feature(op: Op, word: u32) -> &'static str {
    match op {
        Op::Crc32 => "FEAT_CRC32",
        Op::Cas | Op::Casp | Op::AtomicOp => "FEAT_LSE",
        Op::Ldar if word >> 24 & 0x3f == 0x38 => "FEAT_LRCPC",
        Op::Qrdmlah | Op::QrdmlahElement => "FEAT_RDM",
        Op::Dot | Op::DotElement => "FEAT_DotProd",
        Op::Cfinv | Op::Rmif | Op::Setf => "FEAT_FlagM",
        Op::Xaflag | Op::Axflag => "FEAT_FlagM2",
        Op::Barrier if word == 0xd503_30ff => "FEAT_SB",
        Op::DcClean if word >> 8 & 15 == 12 => "FEAT_DPB",
        Op::DcClean if word >> 8 & 15 == 13 => "FEAT_DPB2",
        Op::Pac | Op::Pacga | Op::Ldra => "FEAT_PAuth",
        Op::AddgSubg | Op::Irg | Op::Gmi | Op::Subp | Op::Stg | Op::Ldg | Op::Stgp => "FEAT_MTE",
        Op::Aes => "FEAT_AES",
        Op::Pmull if word >> 22 & 3 == 3 => "FEAT_PMULL",
        Op::Sha1Three | Op::Sha1su0 | Op::Sha1h | Op::Sha1su1 => "FEAT_SHA1",
        Op::Sha256h | Op::Sha256su0 | Op::Sha256su1 => "FEAT_SHA256",
        _ => "",
    }
}

/// What the system says about an extension, or `None` when it does not know the name.
#[cfg(target_vendor = "apple")]
fn has(feature: &str) -> Option<bool> {
    let name = std::ffi::CString::new(format!("hw.optional.arm.{feature}")).ok()?;
    // Eight bytes, as some of these numbers have four and some have eight.
    let (mut value, mut size) = (0_u64, size_of::<u64>());
    // SAFETY: the name ends with 0, `size` says how many bytes there are at `value`, and nothing is set.
    let error = unsafe {
        let value = (&raw mut value).cast();
        libc::sysctlbyname(name.as_ptr(), value, &raw mut size, std::ptr::null_mut(), 0)
    };
    (error == 0).then_some(value != 0)
}
#[cfg(not(target_vendor = "apple"))]
fn has(_: &str) -> Option<bool> {
    None
}

/// Runs a program with one thread of the host for each of its threads: how often, and how often it showed its result.
pub fn run_litmus(litmus: &Litmus) -> (u64, u64) {
    const EACH: usize = 0x100;
    let read_write = libc::PROT_READ | libc::PROT_WRITE;
    let execute = read_write | libc::PROT_EXEC;
    #[cfg(target_vendor = "apple")]
    let code = map_anywhere(execute, libc::MAP_JIT);
    #[cfg(not(target_vendor = "apple"))]
    let code = map_anywhere(execute, 0);
    write_code(|| {
        for (n, words) in litmus.threads.iter().enumerate() {
            // Then STP X4, X5, [X2] and RET.
            let all: Vec<u32> = words.iter().copied().chain([0xa900_1444, 0xd65f_03c0]).collect();
            assert!(all.len() * 4 <= EACH);
            // SAFETY: the mapping has room for EACH bytes for each of the four threads, and may be written in here.
            unsafe {
                code.add(n * EACH).cast::<u32>().copy_from_nonoverlapping(all.as_ptr(), all.len())
            };
        }
        (code, litmus.threads.len() * EACH)
    });
    let numbers = map_anywhere(read_write, 0).cast::<AtomicU64>();
    // SAFETY: both are aligned and inside of the mapping, which is zero at first and is never taken away.
    let numbers: [&AtomicU64; 2] = [0, 0x100].map(|at| unsafe { &*numbers.add(at) });
    let code = code as usize;
    let thread = |n: usize| {
        let [x, y] = numbers.map(AtomicU64::as_ptr);
        move || {
            let mut out = [0; 2];
            type Program = extern "C" fn(*mut u64, *mut u64, *mut u64, u64, u64, u64);
            // SAFETY: the code there only uses X0 to X8, which a function may change, and accesses x, y and `out`.
            unsafe {
                let program: Program = std::mem::transmute(code + n * EACH);
                program(x, y, out.as_mut_ptr(), 0, 0, 0);
            }
            out
        }
    };
    litmus::run(
        litmus,
        2_000_000,
        std::time::Duration::from_secs(2),
        thread,
        || numbers.map(|number| number.load(Ordering::SeqCst)),
        || numbers.iter().for_each(|number| number.store(0, Ordering::SeqCst)),
    )
}

/// Runs the cases, and gives a text about the processor and what was left out, and the results file.
pub fn run_all(cases: &[Case]) -> (String, Vec<u8>) {
    let known: BTreeMap<_, _> = FEATURES.into_iter().map(|name| (name, has(name))).collect();
    let with = |wanted| {
        let names = known.iter().filter(|(_, has)| **has == wanted).map(|(name, _)| *name);
        names.collect::<Vec<_>>().join(" ")
    };
    let mut native = Native::new();
    let mut records = Vec::new();
    let mut skipped: BTreeMap<String, usize> = BTreeMap::new();
    let mut stopped: BTreeMap<String, usize> = BTreeMap::new();
    let mut done = 0;
    for case in cases {
        let op = decode(case.word).expect("a known instruction");
        let feature = feature(op, case.word);
        let reason = match op {
            Op::B | Op::BCond | Op::Cbz | Op::Tbz | Op::BranchReg => "it goes somewhere else",
            // WFE and WFI, which have no result.
            Op::Hint if matches!(case.word >> 5 & 0x7f, 2 | 3) => "it can wait for long",
            _ if known.get(feature) == Some(&Some(false)) => feature,
            _ => "",
        };
        if !reason.is_empty() {
            *skipped.entry(format!("{op:?}: {reason}")).or_default() += 1;
            continue;
        }
        let after = native.run(case.word, &case.before());
        match after.status {
            DONE => done += 1,
            UNDEFINED => *stopped.entry(format!("{op:?}: illegal instruction")).or_default() += 1,
            _ => *stopped.entry(format!("{op:?}: fault")).or_default() += 1,
        }
        write_record(&mut records, case, &after);
    }
    let mut text = format!("an Arm processor ({})\n", std::env::consts::OS);
    text += &format!("It has: {}\n", with(Some(true)));
    text += &format!("It does not have: {}\n", with(Some(false)));
    text += &format!("The system does not say: {}\n", with(None));
    text += &format!("{done} cases ran to their end\n");
    for (list, what) in [(&stopped, "stopped"), (&skipped, "not run")] {
        for (why, count) in list {
            text += &format!("{count} {what}, {why}\n");
        }
    }
    let mut out = header(&text);
    out.extend(records);
    (text, out)
}

/// Whole pages, as macOS has them of 16 KiB.
const MAPPED: usize = 0x4000;
const CODE_PAGE: u64 = CODE & !(MAPPED as u64 - 1);

// Offsets are those of State: V at 0, X at 512, then SP, PC, NZCV, FPCR, FPSR, the status and the host's stack pointer.
// X28 is the state from the first instruction to the last, and X18 is always 0.
macro_rules! blob {
    ($prefix:literal) => {
        global_asm!(
            ".p2align 4",
            concat!(".globl ", $prefix, "nx2_vector_start"),
            concat!(".globl ", $prefix, "nx2_vector_slot"),
            concat!(".globl ", $prefix, "nx2_vector_end"),
            concat!($prefix, "nx2_vector_start:"),
            "stp x29, x30, [sp, #-160]!",
            "stp x19, x20, [sp, #16]",
            "stp x21, x22, [sp, #32]",
            "stp x23, x24, [sp, #48]",
            "stp x25, x26, [sp, #64]",
            "stp x27, x28, [sp, #80]",
            "stp d8, d9, [sp, #96]",
            "stp d10, d11, [sp, #112]",
            "stp d12, d13, [sp, #128]",
            "stp d14, d15, [sp, #144]",
            "mov x28, x0",
            "mov x1, sp",
            "str x1, [x28, #792]",
            ".irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31",
            "ldr q\\n, [x28, #(16 * \\n)]",
            ".endr",
            "ldr w1, [x28, #776]",
            "msr nzcv, x1",
            "ldr w1, [x28, #780]",
            "msr fpcr, x1",
            "msr fpsr, xzr",
            "ldr x1, [x28, #760]",
            "mov sp, x1",
            "clrex",
            "mov x18, xzr",
            ".irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,19,20,21,22,23,24,25,26,27,29,30",
            "ldr x\\n, [x28, #(512 + 8 * \\n)]",
            ".endr",
            concat!($prefix, "nx2_vector_slot:"),
            "nop",
            ".irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,19,20,21,22,23,24,25,26,27,29,30",
            "str x\\n, [x28, #(512 + 8 * \\n)]",
            ".endr",
            "mov x1, sp",
            "str x1, [x28, #760]",
            "mrs x1, nzcv",
            "str w1, [x28, #776]",
            "mrs x1, fpcr",
            "str w1, [x28, #780]",
            "mrs x1, fpsr",
            "str w1, [x28, #784]",
            ".irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31",
            "str q\\n, [x28, #(16 * \\n)]",
            ".endr",
            "msr fpcr, xzr",
            "ldr x1, [x28, #792]",
            "mov sp, x1",
            "ldp x19, x20, [sp, #16]",
            "ldp x21, x22, [sp, #32]",
            "ldp x23, x24, [sp, #48]",
            "ldp x25, x26, [sp, #64]",
            "ldp x27, x28, [sp, #80]",
            "ldp d8, d9, [sp, #96]",
            "ldp d10, d11, [sp, #112]",
            "ldp d12, d13, [sp, #128]",
            "ldp d14, d15, [sp, #144]",
            "ldp x29, x30, [sp], #160",
            "ret",
            concat!($prefix, "nx2_vector_end:"),
        );
    };
}
// Names in C have an underscore before them on macOS.
#[cfg(target_vendor = "apple")]
blob!("_");
#[cfg(not(target_vendor = "apple"))]
blob!("");

unsafe extern "C" {
    static nx2_vector_start: u8;
    static nx2_vector_slot: u8;
    static nx2_vector_end: u8;
}

/// What a signal said, and where the code goes on after one.
static STATUS: AtomicU32 = AtomicU32::new(DONE);
static AFTER: AtomicU64 = AtomicU64::new(0);

/// Goes on behind the instruction, with X28 as it has to be there.
extern "C" fn on_signal(signal: i32, _: *mut libc::siginfo_t, context: *mut c_void) {
    let after = AFTER.load(Ordering::Relaxed);
    let context = context.cast::<libc::ucontext_t>();
    // SAFETY: the system gives a handler that was set with SA_SIGINFO a valid context, which it may change.
    let (pc, x28) = unsafe {
        #[cfg(target_vendor = "apple")]
        let registers = &mut (*(*context).uc_mcontext).__ss;
        #[cfg(target_vendor = "apple")]
        let found = (&raw mut registers.__pc, &raw mut registers.__x[28]);
        #[cfg(not(target_vendor = "apple"))]
        let registers = &mut (*context).uc_mcontext;
        #[cfg(not(target_vendor = "apple"))]
        let found = (&raw mut registers.pc, &raw mut registers.regs[28]);
        found
    };
    // SAFETY: both point into the context, and nothing else uses it now.
    unsafe {
        if pc.read() != CODE {
            // It is not from the instruction: let the program end with the signal.
            libc::signal(signal, libc::SIG_DFL);
            return;
        }
        pc.write(after);
        x28.write(STATE);
    }
    STATUS.store(if signal == libc::SIGILL { UNDEFINED } else { FAULT }, Ordering::Relaxed);
}

/// The pages at the addresses that all the cases use.
pub struct Native {
    code: *mut u8,
    data: *mut u8,
    state: *mut State,
}

fn map(address: u64, protection: i32, flags: i32) -> *mut u8 {
    // SAFETY: without MAP_FIXED the system only takes the address as a wish, and replaces no mapping.
    let at = unsafe {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON | flags;
        libc::mmap(address as *mut c_void, MAPPED, protection, flags, -1, 0)
    };
    assert_eq!(
        at as u64,
        address,
        "the cases need this address: {}",
        std::io::Error::last_os_error()
    );
    at.cast()
}

fn map_anywhere(protection: i32, flags: i32) -> *mut u8 {
    // SAFETY: it is a new mapping, which replaces none.
    let at = unsafe {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON | flags;
        libc::mmap(std::ptr::null_mut(), MAPPED, protection, flags, -1, 0)
    };
    assert!(at != libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
    at.cast()
}

/// Lets `change` write code, and then makes the processor see the bytes that it names.
fn write_code(change: impl FnOnce() -> (*mut u8, usize)) {
    #[cfg(target_vendor = "apple")]
    // SAFETY: it only changes what this thread may do with the MAP_JIT page, and no code of it runs now.
    unsafe {
        libc::pthread_jit_write_protect_np(0);
    }
    let (at, size) = change();
    #[cfg(target_vendor = "apple")]
    // SAFETY: as above, and the range is inside the mapped page.
    unsafe {
        libc::pthread_jit_write_protect_np(1);
        sys_icache_invalidate(at.cast(), size);
    }
    #[cfg(not(target_vendor = "apple"))]
    // SAFETY: the instructions only clean caches, for addresses inside the mapped page. No cache line is shorter than
    // 16 bytes.
    unsafe {
        for offset in (0..size + 16).step_by(16) {
            asm!("dc cvau, {0}", "dsb ish", "ic ivau, {0}", in(reg) at.add(offset));
        }
        asm!("dsb ish", "isb");
    }
}

impl Native {
    pub fn new() -> Self {
        let read_write = libc::PROT_READ | libc::PROT_WRITE;
        #[cfg(target_vendor = "apple")]
        let code = map(CODE_PAGE, read_write | libc::PROT_EXEC, libc::MAP_JIT);
        #[cfg(not(target_vendor = "apple"))]
        let code = map(CODE_PAGE, read_write | libc::PROT_EXEC, 0);
        let native =
            Self { code, data: map(DATA, read_write, 0), state: map(STATE, read_write, 0).cast() };
        const { assert!(size_of::<State>() <= MAPPED) };
        // SAFETY: the three labels are in this order in one function of the program, and the code that is copied is
        // smaller than what is mapped on both sides of CODE. It has only relative and register addresses.
        unsafe {
            let (start, slot) = (&raw const nx2_vector_start, &raw const nx2_vector_slot);
            let before = slot.offset_from(start) as usize;
            let size = (&raw const nx2_vector_end).offset_from(start) as usize;
            assert!(before <= (CODE - CODE_PAGE) as usize && size <= PAGE);
            AFTER.store(CODE + 4, Ordering::Relaxed);
            write_code(|| {
                native.entry().copy_from_nonoverlapping(start, size);
                (native.entry(), size)
            });
        }
        // SAFETY: the handler only uses atomics and its own context, and its stack lives as long as the program.
        unsafe {
            let size = libc::SIGSTKSZ.max(0x10000);
            let stack = Box::leak(vec![0_u8; size].into_boxed_slice());
            let mut alternative: libc::stack_t = std::mem::zeroed();
            alternative.ss_sp = stack.as_mut_ptr().cast();
            alternative.ss_size = size;
            assert_eq!(libc::sigaltstack(&alternative, std::ptr::null_mut()), 0);
            let mut action: libc::sigaction = std::mem::zeroed();
            let handler: extern "C" fn(i32, *mut libc::siginfo_t, *mut c_void) = on_signal;
            action.sa_sigaction = handler as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            for signal in [libc::SIGILL, libc::SIGSEGV, libc::SIGBUS, libc::SIGTRAP] {
                assert_eq!(libc::sigaction(signal, &action, std::ptr::null_mut()), 0);
            }
        }
        native
    }

    fn entry(&self) -> *mut u8 {
        // SAFETY: only the distance of two labels in one function.
        let before =
            unsafe { (&raw const nx2_vector_slot).offset_from(&raw const nx2_vector_start) };
        // SAFETY: new() has checked that the code before the instruction fits between the page's start and CODE.
        unsafe { self.code.add((CODE - CODE_PAGE) as usize - before as usize) }
    }

    /// Runs `word` once.
    pub fn run(&mut self, word: u32, before: &State) -> State {
        write_code(|| {
            // SAFETY: CODE is in the mapped page, which may be written inside of write_code.
            let at = unsafe { self.code.add((CODE - CODE_PAGE) as usize) };
            // SAFETY: as above, and CODE is a multiple of four.
            unsafe { at.cast::<u32>().write(word) };
            (at, 4)
        });
        STATUS.store(DONE, Ordering::Relaxed);
        // SAFETY: both pages are mapped, large enough and only used here. The code is a function with one argument that
        // keeps the registers it has to. The instruction was run by the interpreter first, with these registers: it stays
        // inside of the data's page, and does not jump, call the system or change X18 and X28. If the processor does
        // something else, the handler goes on behind it.
        unsafe {
            self.data.copy_from_nonoverlapping(before.memory.as_ptr(), PAGE);
            self.state.write(before.clone());
            let enter: extern "C" fn(*mut State) = std::mem::transmute(self.entry());
            enter(self.state);
        }
        // SAFETY: the code has stored a whole state there.
        let mut after = unsafe { self.state.read() };
        // SAFETY: the data's page is mapped and has PAGE bytes.
        unsafe { self.data.copy_to_nonoverlapping(after.memory.as_mut_ptr(), PAGE) };
        after.status = STATUS.load(Ordering::Relaxed);
        // The code cannot see it, but the next instruction was reached.
        after.pc = if after.status == DONE { CODE + 4 } else { CODE };
        after
    }
}

#[cfg(target_vendor = "apple")]
unsafe extern "C" {
    fn sys_icache_invalidate(start: *mut c_void, size: usize);
}
