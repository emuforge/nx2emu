//! The host's signals for an access that it does not allow, and for a small number that the guest wants to be zero, when
//! generated code did it.

use std::cell::Cell;
use std::ffi::c_void;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::translate::{EXIT_FAULT, POOL, VECTORS};

/// Where generated code has stopped, and what it had in the host's registers.
#[derive(Clone, Copy)]
pub struct Stopped {
    pub code: usize,
    pub pool: [u64; POOL.len()],
    pub vectors: [u128; VECTORS.len()],
    pub flags: u64,
    pub rcx: u64,
    /// The host stopped at a small operand of arithmetic.
    pub small: bool,
}

/// What the handler needs of the code that runs on this thread.
pub struct Running<'a> {
    /// The host's stack pointer before the code was called.
    pub stack: &'a AtomicU64,
    pub code: Range<usize>,
    pub back: usize,
    pub stopped: Cell<Option<Stopped>>,
}

thread_local! {
    static RUNNING: Cell<*const Running<'static>> = const { Cell::new(std::ptr::null()) };
}

/// The host's numbers for the registers of [`POOL`].
const POOL_NUMBERS: [i32; POOL.len()] = [
    libc::REG_R8,
    libc::REG_R9,
    libc::REG_R10,
    libc::REG_R11,
    libc::REG_RBX,
    libc::REG_R12,
    libc::REG_R13,
    libc::REG_R14,
    libc::REG_RBP,
];

const SIGNALS: [i32; 2] = [libc::SIGSEGV, libc::SIGFPE];

/// What handled the signals before.
static BEFORE: OnceLock<[libc::sigaction; 2]> = OnceLock::new();

/// Lets generated code return when it faults. It does nothing that a signal must not: no lock and no allocation.
extern "C" fn on_fault(signal: i32, info: *mut libc::siginfo_t, context: *mut c_void) {
    // SAFETY: the system gives it for this signal, and nobody else has it now.
    let machine = unsafe { &mut (*context.cast::<libc::ucontext_t>()).uc_mcontext };
    let registers = &mut machine.gregs;
    let code = registers[libc::REG_RIP as usize] as usize;
    // SAFETY: it is null, or `with` keeps it alive on the stack of this thread, which is stopped here.
    let running = unsafe { RUNNING.get().as_ref() };
    let Some(running) = running.filter(|running| running.code.contains(&code)) else {
        pass_on(signal, info, context);
        return;
    };
    let pool = POOL_NUMBERS.map(|number| registers[number as usize] as u64);
    let flags = registers[libc::REG_EFL as usize] as u64;
    let rcx = registers[libc::REG_RCX as usize] as u64;
    #[cfg(not(target_env = "musl"))]
    let vectors = {
        // SAFETY: the kernel always gives them for a 64-bit program.
        let all = unsafe { &(*machine.fpregs)._xmm };
        VECTORS.map(|reg| {
            let [a, b, c, d] = all[reg as usize].element.map(u128::from);
            a | b << 32 | c << 64 | d << 96
        })
    };
    #[cfg(target_env = "musl")]
    let vectors = {
        // On x86-64 Linux, `mcontext_t` matches the kernel `sigcontext` layout: the `fpregs`
        // pointer (`struct _fpstate *`, matching `user_fpregs_struct`) sits immediately after
        // `gregs[23]`. `libc` hides it in `__private` on musl.
        // SAFETY: `machine` is a valid kernel `ucontext_t::uc_mcontext` for a 64-bit signal frame.
        let xmm = unsafe {
            let fpregs_slot = registers.as_ptr().cast::<u64>().add(registers.len());
            let fpregs = (*fpregs_slot) as *const libc::user_fpregs_struct;
            &(*fpregs).xmm_space
        };
        VECTORS.map(|reg| {
            let i = 4 * reg as usize;
            let [a, b, c, d] = [xmm[i], xmm[i + 1], xmm[i + 2], xmm[i + 3]].map(u128::from);
            a | b << 32 | c << 64 | d << 96
        })
    };
    running.stopped.set(Some(Stopped {
        code,
        pool,
        vectors,
        flags,
        rcx,
        small: signal == libc::SIGFPE,
    }));
    registers[libc::REG_RIP as usize] = running.back as i64;
    registers[libc::REG_RSP as usize] = running.stack.load(Relaxed) as i64;
    registers[libc::REG_RAX as usize] = EXIT_FAULT as i64;
}

fn pass_on(signal: i32, info: *mut libc::siginfo_t, context: *mut c_void) {
    let place = SIGNALS.iter().position(|&known| known == signal);
    match BEFORE.get().zip(place).map(|(before, place)| &before[place]) {
        Some(before) if before.sa_sigaction > libc::SIG_IGN => {
            if before.sa_flags & libc::SA_SIGINFO != 0 {
                type Handler = extern "C" fn(i32, *mut libc::siginfo_t, *mut c_void);
                // SAFETY: a handler with this flag has this type.
                let handler: Handler = unsafe { std::mem::transmute(before.sa_sigaction) };
                handler(signal, info, context);
            } else {
                // SAFETY: and one without it has this one.
                let handler: extern "C" fn(i32) =
                    unsafe { std::mem::transmute(before.sa_sigaction) };
                handler(signal);
            }
        }
        // It comes again, and ends the process as it would have.
        // SAFETY: the default is always allowed.
        _ => unsafe {
            libc::signal(signal, libc::SIG_DFL);
        },
    }
}

/// Puts the handlers in place, once for the process.
pub fn catch() {
    BEFORE.get_or_init(|| {
        // SAFETY: the handler has the type that SA_SIGINFO asks for. All zeros is a valid value of the structure.
        SIGNALS.map(|signal| unsafe {
            let mut before: libc::sigaction = std::mem::zeroed();
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_fault as *const () as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
            let result = libc::sigaction(signal, &raw const action, &raw mut before);
            assert_eq!(result, 0, "{}", std::io::Error::last_os_error());
            before
        })
    });
}

/// Calls `run`, which runs generated code, with the handler knowing of it.
pub fn with<R>(running: &Running, run: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            RUNNING.set(std::ptr::null());
        }
    }
    RUNNING.set((&raw const *running).cast());
    let _reset = Reset;
    run()
}
