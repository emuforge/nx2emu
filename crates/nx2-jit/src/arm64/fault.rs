//! Signal handler (`SIGSEGV` and `SIGBUS`) for fastmem accesses that trap in generated ARM64 code.
//!
//! On a fault inside the JIT code buffer, the handler records only the faulting host PC and
//! redirects execution to the shared exit trampoline with `X16 = EXIT_FAULT`. Because all resident
//! guest GPRs, `V0..V31`, `NZCV`, `FPSR`, and runtime pointers remain intact in the interrupted
//! thread state, the exit trampoline saves every guest register cleanly into `ThreadContext`
//! without fragile OS-specific NEON/FP `ucontext_t` parsing.

use std::cell::Cell;
use std::ffi::c_void;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::translate::EXIT_FAULT;

/// Where generated code stopped on a fastmem fault.
#[derive(Clone, Copy)]
pub struct Stopped {
    pub code: usize,
}

/// Active JIT execution state for the current thread.
pub struct Running<'a> {
    pub host_sp: &'a AtomicU64,
    pub host_fp: &'a AtomicU64,
    pub code: Range<usize>,
    pub exit: usize,
    pub stopped: Cell<Option<Stopped>>,
}

thread_local! {
    static RUNNING: Cell<*const Running<'static>> = const { Cell::new(std::ptr::null()) };
}

const SIGNALS: [i32; 2] = [libc::SIGSEGV, libc::SIGBUS];

static BEFORE: OnceLock<[libc::sigaction; 2]> = OnceLock::new();

extern "C" fn on_fault(signal: i32, info: *mut libc::siginfo_t, context: *mut c_void) {
    let uctx = context.cast::<libc::ucontext_t>();
    // SAFETY: the kernel supplies a valid mutable `ucontext_t` to `SA_SIGINFO` signal handlers.
    let pc = unsafe {
        #[cfg(target_vendor = "apple")]
        {
            (*(*uctx).uc_mcontext).__ss.__pc as usize
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            (*uctx).uc_mcontext.pc as usize
        }
    };
    // SAFETY: either null, or points to the `Running` frame live on this thread's stack inside `with`.
    let running = unsafe { RUNNING.get().as_ref() };
    let Some(running) = running.filter(|running| running.code.contains(&pc)) else {
        pass_on(signal, info, context);
        return;
    };
    running.stopped.set(Some(Stopped { code: pc }));
    let host_sp = running.host_sp.load(Relaxed);
    let host_fp = running.host_fp.load(Relaxed);
    // SAFETY: redirecting `pc`, `sp`, `x29`, and `x16` inside this thread's signal context transfers
    // control to `exit_jit`, which preserves all other resident registers into `ThreadContext`.
    unsafe {
        #[cfg(target_vendor = "apple")]
        {
            let ss = &mut (*(*uctx).uc_mcontext).__ss;
            ss.__pc = running.exit as u64;
            ss.__sp = host_sp;
            ss.__fp = host_fp;
            ss.__x[16] = EXIT_FAULT;
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let mc = &mut (*uctx).uc_mcontext;
            mc.pc = running.exit as u64;
            mc.sp = host_sp;
            mc.regs[29] = host_fp;
            mc.regs[16] = EXIT_FAULT;
        }
    }
}

fn pass_on(signal: i32, info: *mut libc::siginfo_t, context: *mut c_void) {
    let place = SIGNALS.iter().position(|&known| known == signal);
    match BEFORE.get().zip(place).map(|(before, place)| &before[place]) {
        Some(before) if before.sa_sigaction > libc::SIG_IGN => {
            if before.sa_flags & libc::SA_SIGINFO != 0 {
                type Handler = extern "C" fn(i32, *mut libc::siginfo_t, *mut c_void);
                // SAFETY: `SA_SIGINFO` handler was previously installed with this signature.
                let handler: Handler = unsafe { std::mem::transmute(before.sa_sigaction) };
                handler(signal, info, context);
            } else {
                // SAFETY: non-`SA_SIGINFO` handler was previously installed with this signature.
                let handler: extern "C" fn(i32) =
                    unsafe { std::mem::transmute(before.sa_sigaction) };
                handler(signal);
            }
        }
        // SAFETY: restoring the default signal action is always valid.
        _ => unsafe {
            libc::signal(signal, libc::SIG_DFL);
        },
    }
}

/// Installs the `SIGSEGV` and `SIGBUS` handlers once for the process.
pub fn catch() {
    BEFORE.get_or_init(|| {
        // SAFETY: `on_fault` matches the `SA_SIGINFO` signature and zero-initialized `sigaction` is valid.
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

/// Runs `run` while `running` is registered with the thread-local fault handler.
pub fn with(running: &Running, run: impl FnOnce() -> u64) -> (u64, Option<Stopped>) {
    RUNNING.set((&raw const *running).cast());
    let exit = run();
    RUNNING.set(std::ptr::null());
    (exit, running.stopped.take())
}
