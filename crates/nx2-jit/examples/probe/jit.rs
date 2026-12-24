//! A small recompiler around either translator: finds blocks, links them, and turns faults of the host into the guest's.
//!
//! Each core has its own code here. An instruction that the translators do not have is done by the interpreter.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Once};
use std::time::Instant;

use nx2_cpu::{Cpu, Exit, Halt, Interpreter, Op, ThreadContext, decode};
use nx2_mem::{AddressSpace, Fault};
use nx2_types::{Clock, VAddr};

use crate::own;

/// The registers as generated code sees them, eight bytes each: X0 to X30, and these.
pub type Registers = [u64; 38];
pub const REG_SP: usize = 31;
pub const REG_PC: usize = 32;
pub const REG_NZCV: usize = 33;
/// TPIDR, and TPIDRRO behind it.
pub const REG_TPIDR: usize = 34;
/// Instructions that may still be done.
pub const REG_BUDGET: usize = 36;
/// The host's stack pointer where the call of the first block returns.
pub const REG_STACK: usize = 37;

/// The low byte of what a block returns: 0 is to go on at PC, 1 SVC and 2 BRK, with their number above.
pub const EXIT_LINK: u64 = 3;
/// Only the signal handler makes it.
const EXIT_FAULT: u64 = 4;

/// The tables: 65,536 entries of an address and its code, and then the code of each link.
pub const SLOTS: usize = 0x10_0000;
const LINKS: usize = 1 << 21;
const CODE_SIZE: usize = 256 << 20;
/// The longest block.
pub const LONGEST: usize = 64;

/// A block that a translator cannot do, and why.
#[derive(Debug)]
pub struct Unsupported(pub Option<Op>);

pub struct Translated {
    pub code: Vec<u8>,
    /// Where each link goes at first. Without any, a link is 0 at first.
    pub stubs: Vec<u32>,
    pub links: u32,
    /// Where the code of an instruction starts, and its address. In the order of the code.
    pub places: Vec<(u32, u64)>,
}

pub type Translate = Box<dyn FnMut(u64, &[u32], u32) -> Result<Translated, Unsupported> + Send>;

/// TPIDR_EL0 is 0, TPIDRRO_EL0 is 1.
pub fn system_register(word: u32) -> Option<usize> {
    [0xd53b_d040, 0xd53b_d060].iter().position(|&known| known == word & !31)
}

pub fn ends_a_block(op: Op) -> bool {
    matches!(op, Op::B | Op::BCond | Op::BranchReg | Op::Brk | Op::Cbz | Op::Svc | Op::Tbz)
}

/// Whether both translators have it. What an Arm processor leaves open is for the interpreter to refuse.
fn supported(word: u32) -> Option<Op> {
    use Op::{
        AddSubExt, AddSubImm, AddSubShift, Adr, B, BCond, Bitfield, BranchReg, Brk, Cbz, Clz,
        CondCmp, CondSel, Div, Extr, Hint, LdStIndexed, LdStReg, LdStUnscaled, LdStUnsigned, Ldar,
        LogicImm, LogicShift, Madd, MaddLong, MovWide, Mrs, MulHigh, Pair, Prfm, Rbit, ShiftReg,
        Stlr, Svc, Tbz,
    };
    let (d, n, second) = (word & 31, word >> 5 & 31, word >> 10 & 31);
    decode(word).filter(|op| match op {
        LdStIndexed => n != d || n == 31,
        Pair => {
            let (load, write_back) = (word >> 22 & 1 == 1, word >> 23 & 1 == 1);
            !(load && d == second || write_back && n != 31 && (n == d || n == second))
        }
        Mrs => system_register(word).is_some(),
        AddSubExt | AddSubImm | AddSubShift | Adr | B | BCond | Bitfield | BranchReg | Brk
        | Cbz | Clz | CondCmp | CondSel | Div | Extr | Hint | Ldar | LdStReg | LdStUnscaled
        | LdStUnsigned | LogicImm | LogicShift | Madd | MaddLong | MovWide | MulHigh | Prfm
        | Rbit | ShiftReg | Stlr | Svc | Tbz => true,
        _ => false,
    })
}

fn map(size: usize, protection: i32) -> *mut u8 {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
    // SAFETY: it is a new mapping, which replaces none.
    let at = unsafe { libc::mmap(std::ptr::null_mut(), size, protection, flags, -1, 0) };
    assert!(at != libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
    at.cast()
}

/// Memory for code, the tables, and the way in.
pub struct Memory {
    code: *mut u8,
    used: usize,
    tables: *mut u8,
    links: u32,
    /// The code after the call of the first block.
    back: usize,
    /// Where the first block goes.
    first: usize,
}

// SAFETY: nobody else has its addresses.
unsafe impl Send for Memory {}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: these are its own mappings, and no code of them runs any more.
        unsafe {
            libc::munmap(self.code.cast(), CODE_SIZE);
            libc::munmap(self.tables.cast(), SLOTS + 8 * LINKS);
        }
    }
}

impl Memory {
    pub fn new() -> Self {
        let write = libc::PROT_READ | libc::PROT_WRITE;
        let (entry, back) = own::Translator::entry();
        let mut memory = Self {
            code: map(CODE_SIZE, write | libc::PROT_EXEC),
            used: 0,
            tables: map(SLOTS + 8 * LINKS, write),
            links: 0,
            back,
            first: 0,
        };
        memory.put(&entry);
        memory.first = memory.used;
        memory.no_block_at_zero();
        memory
    }

    fn put(&mut self, code: &[u8]) -> usize {
        assert!(self.used + code.len() <= CODE_SIZE, "room for code");
        // SAFETY: there is room, and nothing runs in it yet.
        let at = unsafe { self.code.add(self.used) };
        // SAFETY: as above.
        unsafe { at.copy_from_nonoverlapping(code.as_ptr(), code.len()) };
        self.used = (self.used + code.len()).next_multiple_of(16);
        at as usize
    }

    /// An empty entry has the address 0, which belongs to the first one only. So that one gets the address of another.
    fn no_block_at_zero(&self) {
        self.table(0).store(4, Ordering::Relaxed);
    }

    pub fn next_link(&self) -> u32 {
        self.links
    }

    fn table(&self, offset: usize) -> &AtomicU64 {
        assert!(offset < SLOTS + 8 * LINKS);
        // SAFETY: it is inside of the tables and aligned, and they live as long as `self`.
        unsafe { &*self.tables.add(offset).cast::<AtomicU64>() }
    }

    fn link(&self, link: u32, code: usize) {
        self.table(SLOTS + 8 * link as usize).store(code as u64, Ordering::Relaxed);
    }

    /// The next blocks take the code's place. What is linked to it must not run any more.
    pub fn start_again(&mut self) {
        // SAFETY: the tables are its own.
        unsafe { self.tables.write_bytes(0, SLOTS + 8 * self.links as usize) };
        (self.used, self.links) = (self.first, 0);
        self.no_block_at_zero();
    }

    pub fn add(&mut self, block: &Translated) -> usize {
        let at = self.put(&block.code);
        for (link, &stub) in (self.links..).zip(&block.stubs) {
            self.link(link, at + stub as usize);
        }
        self.links += block.links;
        at
    }

    /// Runs from the block at `code` on, until something has to be done here.
    ///
    /// # Safety
    /// `code` is from [`Memory::add`], and `registers` and `view` are of an address space that lives.
    pub unsafe fn enter(&self, registers: &mut Registers, view: *mut u8, code: usize) -> u64 {
        type Entry = extern "C" fn(*mut Registers, *mut u8, *mut u8, usize) -> u64;
        // SAFETY: the code there was made for this type, and does what the caller promises about the rest.
        let entry: Entry = unsafe { std::mem::transmute(self.code) };
        entry(registers, view, self.tables, code)
    }
}

/// What the signal handler needs of the code that runs on this thread.
struct Running {
    registers: *const Registers,
    space: *const AddressSpace,
    view: usize,
    code: std::ops::Range<usize>,
    back: usize,
    fault: Cell<Option<(Fault, usize)>>,
}

thread_local! {
    static RUNNING: Cell<*const Running> = const { Cell::new(std::ptr::null()) };
}

extern "C" fn on_fault(signal: i32, info: *mut libc::siginfo_t, context: *mut c_void) {
    // SAFETY: the system gives both for this signal.
    let (address, registers) = unsafe {
        ((*info).si_addr() as usize, &mut (*context.cast::<libc::ucontext_t>()).uc_mcontext.gregs)
    };
    let code = registers[libc::REG_RIP as usize] as usize;
    // SAFETY: it is null, or of the code that this thread has interrupted here.
    let running = unsafe { RUNNING.get().as_ref() };
    let Some(running) = running.filter(|r| r.code.contains(&code) && address >= r.view) else {
        // It comes again, and ends the process as it would have.
        // SAFETY: the default is always allowed.
        unsafe { libc::signal(signal, libc::SIG_DFL) };
        return;
    };
    // SAFETY: `run` keeps it alive.
    let space = unsafe { &*running.space };
    let at = VAddr((address - running.view) as u64);
    let write = registers[libc::REG_ERR as usize] & 2 != 0;
    // The access tells the tracker what it has to know, and then the host allows it too.
    let done = space.read::<u8>(at).and_then(|byte| match write {
        true => space.compare_exchange(at, byte, byte).map(|_| ()),
        false => Ok(()),
    });
    if let Err(fault) = done {
        running.fault.set(Some((fault, code)));
        registers[libc::REG_RIP as usize] = running.back as i64;
        // SAFETY: `run` keeps it alive.
        registers[libc::REG_RSP as usize] = unsafe { (*running.registers)[REG_STACK] } as i64;
        registers[libc::REG_RAX as usize] = EXIT_FAULT as i64;
    }
}

fn catch_faults() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: the handler has the type that SA_SIGINFO asks for, and does nothing that a signal must not.
        let result = unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_fault as *const () as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_NODEFER | libc::SA_ONSTACK;
            libc::sigaction(libc::SIGSEGV, &raw const action, std::ptr::null_mut())
        };
        assert_eq!(result, 0, "{}", std::io::Error::last_os_error());
    });
}

/// What all cores have done.
#[derive(Default)]
pub struct Totals {
    pub blocks: AtomicU64,
    pub instructions: AtomicU64,
    pub bytes: AtomicU64,
    pub nanoseconds: AtomicU64,
    /// Instructions that the interpreter did.
    pub interpreted: AtomicU64,
}

#[derive(Clone, Copy)]
struct Block {
    code: usize,
    instructions: u64,
}

pub struct Jit {
    space: AddressSpace,
    view: usize,
    translate: Translate,
    memory: Memory,
    /// Nothing for an instruction that is for the interpreter.
    blocks: HashMap<u64, Option<Block>>,
    /// Where each block's code starts, in this order, and its instructions.
    places: Vec<(usize, Vec<(u32, u64)>)>,
    interpreter: Interpreter,
    halt: Halt,
    totals: Arc<Totals>,
}

impl Jit {
    pub fn new(
        space: AddressSpace,
        clock: Arc<dyn Clock>,
        translate: Translate,
        totals: Arc<Totals>,
    ) -> Self {
        catch_faults();
        Self {
            view: space.host_view() as usize,
            interpreter: Interpreter::new(space.clone(), clock),
            space,
            translate,
            memory: Memory::new(),
            blocks: HashMap::new(),
            places: Vec::new(),
            halt: Halt::default(),
            totals,
        }
    }

    fn block(&mut self, pc: u64) -> Option<Block> {
        if let Some(&block) = self.blocks.get(&pc) {
            return block;
        }
        let mut words = Vec::new();
        while words.len() < LONGEST {
            let mut word = [0; 4];
            if self.space.fetch(VAddr(pc + 4 * words.len() as u64), &mut word).is_err() {
                break;
            }
            let word = u32::from_le_bytes(word);
            let Some(op) = supported(word) else { break };
            words.push(word);
            if ends_a_block(op) {
                break;
            }
        }
        let block = (!words.is_empty()).then(|| {
            let start = Instant::now();
            let block =
                (self.translate)(pc, &words, self.memory.next_link()).expect("only what it has");
            let code = self.memory.add(&block);
            let add = |total: &AtomicU64, n: usize| total.fetch_add(n as u64, Ordering::Relaxed);
            add(&self.totals.nanoseconds, start.elapsed().as_nanos() as usize);
            add(&self.totals.blocks, 1);
            add(&self.totals.instructions, words.len());
            add(&self.totals.bytes, block.code.len());
            self.places.push((code, block.places));
            Block { code, instructions: words.len() as u64 }
        });
        self.blocks.insert(pc, block);
        block
    }

    fn forget(&mut self) {
        self.memory.start_again();
        self.blocks.clear();
        self.places.clear();
    }

    /// The instruction whose code is at `code`.
    fn place(&self, code: usize) -> u64 {
        let (start, places) =
            &self.places[self.places.partition_point(|(start, _)| *start <= code) - 1];
        places[places.partition_point(|(at, _)| *at as usize <= code - start) - 1].1
    }

    fn interpret(&mut self, t: &mut ThreadContext, budget: u64) -> Exit {
        self.totals.interpreted.fetch_add(budget, Ordering::Relaxed);
        self.interpreter.run(t, budget)
    }

    fn run_blocks(
        &mut self,
        t: &mut ThreadContext,
        mut budget: u64,
        running: &mut Running,
    ) -> Exit {
        let mut registers = registers_of(t);
        running.registers = &raw const registers;
        let mut link = None;
        while budget > 0 && !self.halt.take() {
            let pc = registers[REG_PC];
            let block = self.block(pc);
            let Some(block) = block.filter(|block| block.instructions <= budget) else {
                let rest = if block.is_some() { budget } else { 1 };
                let mut word = [0; 4];
                let _ = self.space.fetch(VAddr(pc), &mut word);
                into_context(&registers, t);
                let exit = self.interpret(t, rest);
                registers = registers_of(t);
                budget -= rest;
                link = None;
                if exit != Exit::Preempted {
                    return exit;
                }
                if decode(u32::from_le_bytes(word)) == Some(Op::IcIvau) {
                    self.forget();
                }
                continue;
            };
            if let Some(link) = link.take() {
                self.memory.link(link, block.code);
            }
            let entry = (pc << 2 & 0xf_fff0) as usize;
            self.memory.table(entry).store(pc, Ordering::Relaxed);
            self.memory.table(entry + 8).store(block.code as u64, Ordering::Relaxed);
            registers[REG_BUDGET] = budget;
            // SAFETY: the code is from this memory. `run` has set up what a fault needs.
            let exit =
                unsafe { self.memory.enter(&mut registers, self.view as *mut u8, block.code) };
            budget = registers[REG_BUDGET];
            let number = (exit >> 8) as u32;
            match exit & 0xff {
                0 => {}
                EXIT_LINK => link = Some(number),
                EXIT_FAULT => {
                    let (fault, code) = running.fault.take().expect("the handler has set it");
                    registers[REG_PC] = self.place(code);
                    into_context(&registers, t);
                    return Exit::MemoryFault(fault);
                }
                kind => {
                    into_context(&registers, t);
                    return if kind == 1 {
                        Exit::Svc(number as u16)
                    } else {
                        Exit::Breakpoint(number as u16)
                    };
                }
            }
        }
        into_context(&registers, t);
        Exit::Preempted
    }
}

impl Cpu for Jit {
    fn run(&mut self, t: &mut ThreadContext, budget: u64) -> Exit {
        let space = self.space.clone();
        let code = self.memory.code as usize;
        let mut running = Running {
            registers: std::ptr::null(),
            space: &raw const space,
            view: self.view,
            code: code..code + CODE_SIZE,
            back: code + self.memory.back,
            fault: Cell::new(None),
        };
        let running = &raw mut running;
        RUNNING.set(running);
        // SAFETY: it is above, and the handler only reads it, apart from the cell.
        let exit = self.run_blocks(t, budget, unsafe { &mut *running });
        RUNNING.set(std::ptr::null());
        exit
    }

    fn halt(&self) -> Halt {
        self.halt.clone()
    }

    fn invalidate(&mut self, start: VAddr, size: u64) {
        self.interpreter.invalidate(start, size);
        self.forget();
    }
}

pub fn registers_of(t: &ThreadContext) -> Registers {
    let mut registers = [0; 38];
    registers[..31].copy_from_slice(&t.x);
    registers[REG_SP] = t.sp;
    registers[REG_PC] = t.pc;
    registers[REG_NZCV] = t.nzcv.into();
    registers[REG_TPIDR] = t.tpidr_el0;
    registers[REG_TPIDR + 1] = t.tpidrro_el0;
    registers
}

fn into_context(registers: &Registers, t: &mut ThreadContext) {
    t.x.copy_from_slice(&registers[..31]);
    (t.sp, t.pc, t.nzcv) = (registers[REG_SP], registers[REG_PC], registers[REG_NZCV] as u32);
}
