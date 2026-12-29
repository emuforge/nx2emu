//! Makes x86-64 code out of a block of the guest's.
//!
//! It goes through the block once. Guest registers are kept in host registers until the end or until these run out, and
//! the guest's flags stay in the host's for as long as nothing overwrites them. See [`host_can`] for what it needs.

mod atomic;
mod integer;
mod vector;

pub use integer::structure_size;
pub use vector::operands;

use std::mem::offset_of;
use std::ops::{Deref, DerefMut};

use nx2_cpu::{Exclusive, Op, ThreadContext, decode};

use crate::Counts;
use crate::assembler::{Address, Assembler, RAX, RCX, RDX, Reg};
use crate::core::Core;
use crate::fault::Stopped;
use crate::trace::{Step, Trace, jump, reads_flags, writes_flags};

// The guest's registers by number: X0 to X30, and these.
const REG_SP: usize = 31;
const REG_PC: usize = 32;
/// TPIDR, and TPIDRRO behind it.
const REG_TPIDR: usize = 33;

/// The words of a core's table, eight bytes each. This one is for the instructions that may still be done.
pub const WORD_BUDGET: usize = 0;
/// The host's stack pointer before the call of the first block.
pub const WORD_STACK: usize = 1;
/// MXCSR for generated code, and the host's behind it.
pub const WORD_MXCSR: usize = 2;
/// The guest's flags while generated code runs, as LAHF and SETO give them: N, Z, C and V are bits 15, 14, 8 and 0, and the
/// others are anything. The context gets them when it leaves, and for the interpreter's arithmetic.
pub const WORD_FLAGS: usize = 4;
const FLAG_BITS: u32 = 0xc101;
/// Pointer to `AddressSpace::fast_table()` (`*const AtomicU64`) for inline 4 KiB software-TLB lookups.
pub const WORD_FAST_TABLE: usize = 5;
/// Mask `0x0000_00ff_ffff_f000` for extracting the 4 KiB-aligned guest physical page from `fast_table`.
pub const WORD_PADDR_MASK: usize = 6;
/// Scratch slot used by inline atomic exchanges to preserve `VERSION` / resolved physical offset.
pub const WORD_SCRATCH: usize = 7;
/// Optional pointer to a pinned [`crate::tsc::FastClock`] for inline `rdtsc` `CNTPCT_EL0` reads.
pub const WORD_FAST_CLOCK: usize = 8;
/// Number of intra-block / loop-invariant software-TLB cache slots.
pub const TLB_SLOTS: usize = 6;
/// Words per software-TLB slot: `[vbase, host_paddr, limit]`.
pub const TLB_STRIDE: usize = 3;
/// Software-TLB cache (`TLB_SLOTS` consecutive `(vbase, host_paddr, limit)` triples), placed in
/// words `9..27` so every slot word fits in an `i8` `disp8` offset from `R15`.
pub const WORD_TLB_BASE: usize = 9;
/// Numbers for the check of results, first for lanes of 32 bits and then of 64: all bits but the sign,
/// infinity (above which are NaNs), and the smallest normal number. Then for one 64-bit number:
/// infinity and the smallest normal number, both shifted left by one bit. Finally 1.0 in 32 and 64 bits
/// for flushing denormal winners of FMAX/FMIN under DAZ/FTZ.
/// Words `21..=31` (`+0..=+10`, used by `with_table`) all fit in an `i8` `disp8` offset from `R15`.
pub const WORD_NUMBERS: usize = WORD_TLB_BASE + TLB_STRIDE * TLB_SLOTS;
pub const NUMBERS: [u64; 26] = {
    let (all, inf, least, one) = (0x7fff_ffff, 0x7f80_0000, 0x0080_0000, 0x3f80_0000);
    let (all_64, inf_64, least_64, one_64) =
        (u64::MAX >> 1, 0x7ff0_0000_0000_0000, 1 << 52, 0x3ff0_0000_0000_0000);
    let sign_32 = 0x8000_0000u64;
    let sign_64 = 1u64 << 63;
    [
        all | all << 32,
        all | all << 32,
        inf | inf << 32,
        inf | inf << 32,
        least | least << 32,
        least | least << 32,
        all_64,
        all_64,
        inf_64,
        inf_64,
        least_64,
        least_64,
        0x7ff << 53,
        1 << 53,
        one | one << 32,
        one | one << 32,
        one_64,
        one_64,
        // Scalar sign masks (upper lanes strictly zero so VPXOR preserves upper zeros):
        // +18: scalar f32, +20: scalar f64.
        sign_32,
        0,
        sign_64,
        0,
        // Vector sign masks: +22: 4x f32, +24: 2x f64.
        sign_32 | sign_32 << 32,
        sign_32 | sign_32 << 32,
        sign_64,
        sign_64,
    ]
};
/// What an atomic access is done with: the core, and a function, which is an [`Atomic`].
pub const WORD_CORE: usize = WORD_NUMBERS + NUMBERS.len();
pub const WORD_ATOMIC: usize = WORD_CORE + 1;
/// The versions of [`nx2_mem::Version`].
pub const WORD_VERSIONS: usize = WORD_CORE + 2;
/// What the interpreter's arithmetic is done with: a function, which is an [`Outside`], and its counts.
pub const WORD_ARITHMETIC: usize = WORD_CORE + 3;
pub const WORD_COUNTS: usize = WORD_CORE + 4;
/// Reads the guest counter ticks, which is a [`Ticks`].
pub const WORD_TICKS: usize = WORD_CORE + 5;
/// Behind them are the entries for the lookup, an address and its code each.
pub const WORD_ENTRIES: usize = WORD_TICKS + 1;
pub const ENTRIES: usize = 0x1_0000;
pub const WORDS: usize = WORD_ENTRIES + 2 * ENTRIES;
/// The registers for the table and the context point this many bytes behind their starts, so that short offsets reach more.
pub const AHEAD: usize = 128;

/// Why generated code came back: the low byte of what it returns, with a number above it. This one is to go on at PC.
pub const EXIT_GO_ON: u64 = 0;
/// `SVC`, with its number.
pub const EXIT_SVC: u64 = 1;
/// `BRK`, with its number.
pub const EXIT_BRK: u64 = 2;
/// To go on at PC, and the link with this number can go there from now on.
pub const EXIT_LINK: u64 = 3;
/// Only the signal handler makes it.
pub const EXIT_FAULT: u64 = 4;
/// The block at PC has more instructions than may still be done.
pub const EXIT_LATE: u64 = 5;

/// An atomic access could not be done, and nothing has changed. The number has the instruction's in the block, and from bit 8
/// on the length of the block.
pub const EXIT_ATOMIC: u64 = 6;

/// The block at PC has counted down its runs, and nothing of this one was done.
pub const EXIT_OFTEN: u64 = 7;

/// Inline 4 KiB software-TLB miss (unmapped, cross-page, watched/GPU-written page, or TBI tag):
/// registers, flags, PC, and remaining budget are already flushed into `ThreadContext` and `Table`.
pub const EXIT_SOFT_FAULT: u64 = 8;

/// Does an instruction, whose operation has a number in [`ATOMIC`]. It gives 0 when it was done.
pub type Atomic = unsafe extern "C" fn(t: *mut ThreadContext, *const Core, u32, usize) -> u32;
pub const ATOMIC: [Op; 7] =
    [Op::Ldxr, Op::Ldxp, Op::Stxr, Op::Stxp, Op::Cas, Op::Casp, Op::AtomicOp];

/// Does an arithmetic instruction, whose operation is given by its number.
pub type Outside = unsafe extern "C" fn(t: *mut ThreadContext, *const Counts, usize, word: u32);

/// Reads the guest counter ticks (`CNTPCT_EL0` / `CNTVCT_EL0`).
pub type Ticks = unsafe extern "C" fn(*const Core) -> u64;

/// The longest block, in instructions.
pub const LONGEST: usize = 128;
/// The bits of an address space.
pub const ADDRESS_BITS: u32 = 39;

/// The generated code of a block.
/// Positions in it are seen from the start of `code`.
pub struct Translated {
    pub code: Vec<u8>,
    /// What is seldom needed. It goes to another place, so that it does not take room next to what is.
    pub far: Vec<u8>,
    pub links: Vec<Link>,
    /// The link of a loop to its own start, and where that is. Its stub is for when the block is taken away.
    pub again: Option<(u32, i64)>,
    pub places: Vec<Place>,
}

/// A jump to another block.
#[derive(Clone, Copy)]
pub struct Link {
    /// Where its distance is, which is a multiple of 4, and is counted from its end.
    pub at: i64,
    /// Where it goes while the other block is not known.
    pub stub: i64,
}

/// Where a block is going to be, seen from its start.
#[derive(Clone, Copy)]
pub struct Around {
    /// Its code that is seldom needed.
    pub far: i64,
    /// See [`Shared`].
    pub back: i64,
    pub miss: i64,
    pub look_up: i64,
    pub outside: i64,
    pub atomic: i64,
    pub ticks: i64,
    pub rsqrte_lut: i64,
    pub recpe_lut: i64,
    /// Where it counts, when it does: 32 bits for its runs, which go down, and then for each conditional jump how often the
    /// block was left there.
    pub tally: Option<i64>,
    /// Skip per-op NaN payload and `smallest_normal` `FPSR.UFC` fallback traps.
    pub fast_fp: bool,
}

/// Code that can fault, up to the next place, and how to get the guest's registers back from there.
#[derive(Clone, Copy)]
pub struct Place {
    pub at: u32,
    /// The instruction's number in the block.
    pub index: u8,
    /// The guest register whose newest value is in each register of [`POOL`], or [`NOTHING`].
    held: [u8; POOL.len()],
    /// The same for [`VECTORS`].
    vectors: [u8; VECTORS.len()],
    flags: Flags,
    /// The core has bit 0 of the [`nx2_mem::Version`] whose address is in RCX, and the exchange is not done.
    pub exchanges: bool,
    /// The code has looked for small operands.
    pub small: bool,
}

const NOTHING: u8 = 0xff;

impl Place {
    /// Brings `t` up to date with what the host had in its registers.
    pub fn restore(&self, t: &mut ThreadContext, stopped: &Stopped) {
        for (&guest, &value) in self.held.iter().zip(&stopped.pool) {
            if guest != NOTHING {
                *t.x.get_mut(guest as usize).unwrap_or(&mut t.sp) = value;
            }
        }
        for (&guest, &value) in self.vectors.iter().zip(&stopped.vectors) {
            if guest != NOTHING {
                t.v[guest as usize] = value;
            }
        }
        if let Flags::Host { inverted } = self.flags {
            let bit = |n: u32| (stopped.flags >> n) as u32 & 1;
            let carry = bit(0) ^ u32::from(inverted);
            t.nzcv = bit(7) << 31 | bit(6) << 30 | carry << 29 | bit(11) << 28;
        }
    }
}

pub const fn bits(word: u32, low: u32, count: u32) -> u32 {
    word >> low & ((1 << count) - 1)
}

pub const fn bit(word: u32, n: u32) -> bool {
    word >> n & 1 == 1
}

pub const fn sign_extend(value: u32, size: u32) -> i64 {
    ((value as u64) << (64 - size)) as i64 >> (64 - size)
}

/// The polynomial of CRC32, with its lowest bit for the highest power.
const CHECKSUM: u64 = 0x1_db71_0641;

/// What gives 1 when multiplied with [`CHECKSUM`], in the low 64 bits.
const CHECKSUM_INVERSE: u64 = {
    let (mut inverse, mut rest, mut n) = (0, 1_u64, 0);
    while n < 64 {
        if rest >> n & 1 == 1 {
            inverse |= 1 << n;
            rest ^= CHECKSUM << n;
        }
        n += 1;
    }
    inverse
};

/// The number of a logical operation with an immediate.
fn bit_mask(word: u32) -> u64 {
    let (n, rotate, ones) = (bits(word, 22, 1), bits(word, 16, 6), bits(word, 10, 6));
    let length = 31 - (n << 6 | (!ones & 0x3f)).leading_zeros();
    let size = 1 << length;
    let (ones, rotate) = (ones & (size - 1), rotate & (size - 1));
    let mut mask = u64::MAX >> (63 - ones);
    let mut filled = size;
    while filled < 64 {
        mask |= mask << filled;
        filled *= 2;
    }
    mask.rotate_right(rotate)
}

/// Instruction and data cache lines of 64 bytes, matching `nx2_cpu::Interpreter`.
const CTR_EL0_VALUE: u64 = 0x8444_c004;
/// `DC ZVA` clears 64 bytes, matching `nx2_cpu::Interpreter`.
const DCZID_EL0_VALUE: u64 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum SystemRegister {
    TpidrEl0,
    TpidrroEl0,
    CtrEl0,
    DczidEl0,
    CntfrqEl0,
    Cntpct,
}

fn system_register(word: u32) -> Option<SystemRegister> {
    match word & !31 {
        0xd53b_d040 => Some(SystemRegister::TpidrEl0),
        0xd53b_d060 => Some(SystemRegister::TpidrroEl0),
        0xd53b_0020 => Some(SystemRegister::CtrEl0),
        0xd53b_00e0 => Some(SystemRegister::DczidEl0),
        0xd53b_e000 => Some(SystemRegister::CntfrqEl0),
        0xd53b_e020 | 0xd53b_e040 => Some(SystemRegister::Cntpct),
        _ => None,
    }
}

/// Whether `word` is an `MRS` of the wall-clock counter (`CNTPCT_EL0` or `CNTVCT_EL0`).
pub fn is_counter_mrs(word: u32) -> bool {
    system_register(word) == Some(SystemRegister::Cntpct)
}

pub fn ends_a_block(op: Op) -> bool {
    matches!(op, Op::B | Op::BCond | Op::BranchReg | Op::Brk | Op::Cbz | Op::Svc | Op::Tbz)
}

/// Whether the guest can stop at this instruction with a fault of memory.
pub fn can_fault(op: Op) -> bool {
    accesses_memory(op) || ATOMIC.contains(&op)
}

fn accesses_memory(op: Op) -> bool {
    matches!(
        op,
        Op::LdStIndexed
            | Op::LdStReg
            | Op::LdStUnscaled
            | Op::LdStUnsigned
            | Op::LdrLit
            | Op::Ldar
            | Op::Pair
            | Op::Stlr
            | Op::LdStSimdIndexed
            | Op::LdStSimdReg
            | Op::LdStSimdUnscaled
            | Op::LdStSimdUnsigned
            | Op::LdrLitSimd
            | Op::PairSimd
            | Op::Structures
            | Op::StructureElement
            | Op::DcClean
    )
}

/// The operation, if it is one that is translated. What an Arm processor leaves open is for the interpreter.
pub fn supported(word: u32) -> Option<Op> {
    decode(word).filter(|&op| can(op, word))
}

/// As [`supported`], for the word's operation.
pub fn can(op: Op, word: u32) -> bool {
    use Op::{
        AdcSbc, AddSubExt, AddSubImm, AddSubShift, Adr, B, BCond, Barrier, Bitfield, BranchReg,
        Brk, Cbz, Clrex, Clz, CondCmp, CondSel, Crc32, Div, Extr, Hint, LdStIndexed, LdStReg,
        LdStUnscaled, LdStUnsigned, Ldar, LdrLit, LdrLitSimd, LogicImm, LogicShift, Madd, MaddLong,
        MovWide, Mrs, MulHigh, Pair, Prfm, Rbit, Rev, ShiftReg, Stlr, Svc, Tbz,
    };
    let (d, n, second) = (word & 31, word >> 5 & 31, word >> 10 & 31);
    match op {
        LdStIndexed => n != d || n == 31,
        Pair => {
            let (load, write_back) = (word >> 22 & 1 == 1, word >> 23 & 1 == 1);
            !(load && d == second || write_back && n != 31 && (n == d || n == second))
        }
        Mrs => system_register(word).is_some(),
        AdcSbc | AddSubExt | AddSubImm | AddSubShift | Adr | B | BCond | Bitfield | BranchReg
        | Brk | Cbz | Clrex | Clz | CondCmp | CondSel | Div | Extr | Hint | Ldar | LdrLit
        | LdrLitSimd | LdStReg | LdStUnscaled | LdStUnsigned | LogicImm | LogicShift | Madd
        | MaddLong | MovWide | MulHigh | Prfm | Rbit | ShiftReg | Stlr | Svc | Tbz => true,
        // DMB and DSB, and not ISB. REV16 of X registers is missing.
        Barrier => matches!(bits(word, 5, 3), 4 | 5),
        Rev => bits(word, 10, 2) != 1 || !bit(word, 31),
        Crc32 => true,
        // Of address 0, it is for the interpreter.
        Op::DcClean => d != 31,
        _ if ATOMIC.contains(&op) => true,
        // Without a translation, a block calls the interpreter's function. It has none for accesses to memory.
        _ => is_vector(op) || vector::can(op, word),
    }
}

/// Everything from here on in the decoder's table is arithmetic of numbers and vectors.
pub fn is_vector(op: Op) -> bool {
    op as usize >= Op::FmovReg as usize
}

/// Whether this processor has the instructions that generated code uses.
pub fn host_can() -> bool {
    is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("sse4.2")
        && is_x86_feature_detected!("pclmulqdq")
}

/// Guest memory, and [`ADDRESS_BITS`] more: the view starts at a page, so the low six bits are a count for SHRX.
const RSI: Reg = 6;
/// The guest's context.
const RDI: Reg = 7;
/// The core's table.
const TABLES: Reg = 15;
/// The host's stack. Each call of the guest that has not returned can have 16 bytes there, see [`Block::call`].
pub(super) const RSP: Reg = 4;
/// Those that hold guest registers (9 GPRs: R8..R11, RBX, R12..R14, RBP).
/// RBP is freed by updating `WORD_BUDGET` directly in `[R15 - 128]` (`disp8`) once per block.
pub const POOL: [Reg; 9] = [8, 9, 10, 11, 3, 12, 13, 14, 5];
/// Those of vectors. XMM0 to XMM3 are for one instruction only.
pub const VECTORS: [Reg; 12] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Conditions as x86 numbers them.
const CC_ALWAYS: u8 = 16;

#[derive(Clone, Copy, PartialEq)]
enum Flags {
    /// In the guest's registers.
    Memory,
    /// In the host's flags. `inverted`: the host's carry is the opposite of the guest's, as after a subtraction.
    Host { inverted: bool },
}

#[derive(Clone, Copy)]
struct Held {
    guest: u32,
    changed: bool,
    used: usize,
}

/// A vector register of the guest in one of the host. Above `size` bytes, all is zero.
#[derive(Clone, Copy)]
struct HeldVector {
    guest: u32,
    changed: bool,
    used: usize,
    size: u32,
}

/// What all of the host's registers have, by their numbers.
#[derive(Clone, Copy, Default)]
struct Registers {
    general: [Option<Held>; 16],
    vectors: [Option<HeldVector>; 16],
}

/// The guest registers that a block uses, and those that it changes, one bit each. First X and SP, and then V.
#[derive(Clone, Copy)]
struct Used {
    general: (u64, u64),
    vectors: (u32, u32),
    /// Guest GPRs written by something other than `move_base` or small same-register `AddSubImm`.
    unsafe_base_writes: u64,
    gpr_hits: [u16; 64],
    vec_hits: [u16; 32],
}

impl Default for Used {
    fn default() -> Self {
        Self {
            general: (0, 0),
            vectors: (0, 0),
            unsafe_base_writes: 0,
            gpr_hits: [0; 64],
            vec_hits: [0; 32],
        }
    }
}

struct Block {
    /// What is being written, and what was written before when that is the far code.
    asm: Assembler,
    near: Option<Vec<u8>>,
    around: Around,
    held: Registers,
    /// Host registers that this instruction uses.
    pinned: u16,
    pinned_vectors: u16,
    used: Used,
    /// Whether the block is a self-loop with a direct back-edge to `head`.
    fixed: bool,
    /// Host GPRs in `POOL` pinned across the entire loop (`<= 8` when all fit, or top 4 otherwise).
    fixed_regs: u16,
    /// Host XMMs in `VECTORS` pinned across the entire loop (`<= 12` when all fit, or top 8 otherwise).
    fixed_vector_regs: u16,
    /// Whether the instruction can still be given up.
    in_arithmetic: bool,
    /// The guest registers whose number is in the program.
    known: [Option<u64>; 64],
    /// The word of the next instruction, when it follows in the block.
    next: Option<u32>,
    now: usize,
    length: usize,
    flags: Flags,
    /// Whether the flags from before this instruction are still wanted, and those after it.
    wanted: (bool, bool),
    pc: u64,
    /// Where each jump to another block has its distance, and where it goes.
    links: Vec<(i64, u64)>,
    places: Vec<Place>,
    /// Guest registers with an address that cannot reach past the space around the view, one bit each.
    checked: u64,
    /// What was held before the arithmetic of this instruction, and the ends of the jumps to where it is given up.
    before: Registers,
    given_up: Vec<i64>,
    /// The instruction had small operands before. See [`crate::trace::Usual`].
    small: bool,
    /// Constant 64-bit value for a folded read-only load (`Step::const_u64`).
    const_u64: Option<u64>,
    /// The end of the jump for when it has one now. There is no result then.
    found_small: Option<i64>,
    /// Where the last check of a result ends.
    checked_result: i64,
    cold: Vec<Cold>,
    slow: Vec<atomic::Slow>,
    sides: Vec<Side>,
    soft_misses: Vec<SoftMiss>,
    tlb_refills: Vec<TlbRefill>,
    cached_tlb: [Option<CachedTlb>; TLB_SLOTS],
    tlb_next: u8,
    last_mention: [u8; 32],
    last_vec_mention: [u8; 32],
    save_tlb: Vec<bool>,
    coalesce: Vec<CoalesceRole>,
    /// See [`Side`].
    returns: Option<u64>,
    again: Option<Again>,
}

/// Straight-line same-base memory-access coalescing plan for a single step in a block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CoalesceRole {
    None,
    /// First op in a straight-line group of >= 2 ops sharing an unmodified base register.
    /// Resolves `[ea_base + min_off .. ea_base + min_off + group_span)` once into `RCX`
    /// (host pointer), spills `RCX` to `WORD_SCRATCH` if any follower needs a reload, and
    /// accesses `[RCX + self_delta]`.
    Leader {
        min_off: i32,
        group_span: u32,
        group_write: bool,
        self_delta: i32,
        spill_rcx: bool,
    },
    /// Subsequent op in a coalesced group; reuses `RCX` (reloading from `WORD_SCRATCH` only
    /// when an intervening instruction may have clobbered `RCX`) and accesses `[RCX + self_delta]`.
    Follower {
        self_delta: i32,
        reload_rcx: bool,
    },
}

/// Intra-block or loop-invariant cached 4 KiB software-TLB page for a guest base register.
#[derive(Clone, Copy)]
struct CachedTlb {
    guest: u32,
    writable: bool,
    /// When `Some(limit)`, pre-allocated before a loop `head` with `limit_word = 0` so iteration 0
    /// refills `(vbase, paddr, limit = 4097 - max_span)` and subsequent iterations validate
    /// `(ea - vbase) < [TABLES + limit_word]` in 5 instructions across the back-edge.
    loop_limit: Option<u64>,
}

/// Cold `far` refill stub when a cached-base access misses its 4 KiB page (or on loop iter 0).
struct TlbRefill {
    from: i64,
    rejoin: i64,
    ea_base: Reg,
    offset: i32,
    span: u32,
    is_write: bool,
    slot_idx: usize,
    update_slot: bool,
    loop_limit: Option<u64>,
    held: Registers,
    flags: Flags,
    pc: u64,
    left: usize,
}

/// A software-TLB miss stub placed in the cold `far` section of a block.
struct SoftMiss {
    from_range: i64,
    from_cross: Option<i64>,
    from_perm: i64,
    rejoin: i64,
    is_write: bool,
    held: Registers,
    flags: Flags,
    pc: u64,
    left: usize,
}

/// How a loop goes to its start: the number of the link, and where it goes, now and when the block is taken away.
#[derive(Clone, Copy)]
struct Again {
    link: usize,
    head: i64,
    out: i64,
}

/// A way out of the middle of a block: the end of the jump that leads here, what is held, and how many instructions were
/// counted and not done.
struct Side {
    from: i64,
    held: Registers,
    flags: Flags,
    target: u64,
    left: usize,
    /// It is in a call whose return is in this block: where that goes.
    returns: Option<u64>,
}

/// An instruction that was given up: the jumps that lead here, where it goes on, and what is held before and after it.
struct Cold {
    /// See [`Block::found_small`].
    small: Option<i64>,
    /// Where the check of its result ends, when NaN results can be fixed without calling the interpreter.
    fast_nan: Option<i64>,
    from: Vec<i64>,
    back: i64,
    before: Registers,
    after: Registers,
    op: Op,
    word: u32,
}

/// The code of a block. X86-64 comes to it with a jump, with RDI, RSI, RBP and R15 as they are named above. `first_link` is
/// the number of its first link.
pub fn translate(trace: &Trace, first_link: u32, around: Around) -> Translated {
    let used = (loops(trace) && around.tally.is_none()).then(|| {
        // What it holds (and per-register access frequency) is known when translated once.
        let mut block = Block::new(trace, around);
        block.body(trace, None);
        block.used
    });
    let mut block = Block::new(trace, around);
    block.body(trace, used);
    let links = (0..block.links.len())
        .map(|n| {
            let (at, target) = block.links[n];
            let known = block.again.filter(|again| again.link == n);
            let stub = known.map_or(block.here(), |again| again.out);
            if known.is_none() {
                block.leave(target, EXIT_LINK | u64::from(first_link + n as u32) << 8);
            }
            Link { at, stub }
        })
        .collect();
    let again = block.again.map(|again| (again.link as u32, again.head));
    let code = block.near.expect("the body ends in the far code");
    Translated { code, far: block.asm.code, links, again, places: block.places }
}

/// Whether the block's end goes to its start.
fn loops(trace: &Trace) -> bool {
    let (Some(first), Some(last)) = (trace.steps.first(), trace.steps.last()) else { return false };
    match jump(last) {
        Some((target, _)) => target == first.pc && !last.follows,
        None => false,
    }
}

/// What all blocks need. The positions are of the entry, and those of [`Shared`].
pub struct Shared {
    pub code: Vec<u8>,
    /// Where blocks go to leave, with the number for it in RAX.
    pub back: usize,
    /// What a block calls for the interpreter's arithmetic, with the operation and the word in RDX and RCX. It keeps all
    /// registers of [`POOL`] and [`VECTORS`].
    pub outside: usize,
    /// The same for the interpreter's atomic accesses, with the word and the number in [`ATOMIC`] in RDX and RCX. EAX is not 0
    /// when it could not be done.
    pub atomic: usize,
    /// Reads the guest counter ticks, returning the value in RAX while preserving all [`POOL`] and [`VECTORS`] registers.
    pub ticks: usize,
    /// For a lookup that finds nothing: the address is in RDX.
    pub miss: usize,
    /// Goes to the block at the address in RDX.
    pub look_up: usize,
    /// 256-entry pre-shifted (`<< 15`) lookup tables for FRSQRTE and FRECPE.
    pub rsqrte_lut: usize,
    pub recpe_lut: usize,
}

/// It starts with an `extern "C" fn(context, view, table, code) -> exit`, which calls a block. The addresses of the context and
/// the table are [`AHEAD`] of their starts.
pub fn shared() -> Shared {
    // An instruction with a word of the table, whose address is in RDX or R15.
    let table = |code: &mut Vec<u8>, bytes: &[u8], word: usize| {
        code.extend(bytes);
        code.extend(Block::table(word).offset.to_le_bytes());
    };
    let nzcv = Block::context(offset_of!(ThreadContext, nzcv)).offset.to_le_bytes();
    // The guest's flags from the context to the table, with R15 for it, and back. Both change RAX and RCX.
    let flags_in = |code: &mut Vec<u8>| {
        code.extend([0x8b, 0x87]); // MOV EAX
        code.extend(nzcv);
        code.extend([0xc1, 0xe8, 28, 0xb9]); // SHR, and MOV ECX
        code.extend(FLAG_BITS.to_le_bytes());
        code.extend([0xc4, 0xe2, 0x7b, 0xf5, 0xc1]); // PDEP EAX, EAX, ECX
        table(code, &[0x41, 0x89, 0x87], WORD_FLAGS);
    };
    let flags_out = |code: &mut Vec<u8>| {
        table(code, &[0x41, 0x8b, 0x87], WORD_FLAGS);
        code.push(0xb9);
        code.extend(FLAG_BITS.to_le_bytes());
        code.extend([0xc4, 0xe2, 0x7a, 0xf5, 0xc1, 0xc1, 0xe0, 28]); // PEXT EAX, EAX, ECX, and SHL
        code.extend([0x89, 0x87]);
        code.extend(nzcv);
    };
    let mut code = vec![0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57];
    code.extend([0x48, 0x83, 0xec, 8]); // SUB RSP, 8
    table(&mut code, &[0x48, 0x89, 0xa2], WORD_STACK); // MOV
    table(&mut code, &[0x0f, 0xae, 0x9a], WORD_MXCSR + 1); // STMXCSR
    table(&mut code, &[0x0f, 0xae, 0x92], WORD_MXCSR); // LDMXCSR
    code.extend([0x49, 0x89, 0xd7, 0x51]); // MOV R15, RDX and PUSH RCX
    flags_in(&mut code);
    code.extend([0x59, 0xff, 0xd1]); // POP and CALL RCX
    let miss = code.len();
    code.extend([0x48, 0x89, 0x97]); // MOV
    code.extend(Block::slot(REG_PC).offset.to_le_bytes());
    code.extend([0x31, 0xc0]); // XOR EAX, EAX, which is EXIT_GO_ON
    let back = code.len();
    table(&mut code, &[0x49, 0x8b, 0xa7], WORD_STACK); // MOV RSP
    code.push(0x50); // PUSH RAX
    flags_out(&mut code);
    code.push(0x58);
    table(&mut code, &[0x41, 0x0f, 0xae, 0x9f], WORD_MXCSR);
    table(&mut code, &[0x41, 0x0f, 0xae, 0x97], WORD_MXCSR + 1);
    code.extend([0x48, 0x83, 0xc4, 8]);
    code.extend([0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5d, 0x5b, 0xc3]);
    let keep = |code: &mut Vec<u8>, load: bool| {
        for n in 0..12_u8 {
            let reg = n + 4;
            // MOVUPS and MOV with RSP and an offset
            code.extend((reg >= 8).then_some(0x44));
            code.extend([0x0f, 0x11 - u8::from(load), 0x84 | (reg & 7) << 3, 0x24]);
            code.extend((16 * u32::from(n)).to_le_bytes());
        }
        for n in 0..4_u8 {
            code.extend([0x4c, if load { 0x8b } else { 0x89 }, 0x84 | n << 3, 0x24]);
            code.extend((192 + 8 * u32::from(n)).to_le_bytes());
        }
    };
    let mut calls = |function: usize, argument: usize, flags: bool| {
        let start = code.len();
        code.extend([0x57, 0x56]); // PUSH RDI and RSI
        code.extend([0x48, 0x81, 0xec, 0xe0, 0, 0, 0]); // SUB RSP, 224
        keep(&mut code, false);
        table(&mut code, &[0x41, 0x0f, 0xae, 0x9f], WORD_MXCSR);
        table(&mut code, &[0x41, 0x0f, 0xae, 0x97], WORD_MXCSR + 1);
        if flags {
            code.push(0x51); // PUSH RCX
            flags_out(&mut code);
            code.push(0x59);
        }
        table(&mut code, &[0x49, 0x8b, 0xb7], argument); // MOV RSI
        code.extend(CONTEXT);
        table(&mut code, &[0x41, 0xff, 0x97], function); // CALL
        table(&mut code, &[0x41, 0x0f, 0xae, 0x97], WORD_MXCSR);
        keep(&mut code, true);
        code.extend([0x48, 0x81, 0xc4, 0xe0, 0, 0, 0]); // ADD RSP, 224
        code.extend([0x5e, 0x5f]);
        if flags {
            flags_in(&mut code);
        }
        code.push(0xc3);
        start
    };
    let outside = calls(WORD_ARITHMETIC, WORD_COUNTS, true);
    let atomic = calls(WORD_ATOMIC, WORD_CORE, false);
    let ticks = {
        let start = code.len();
        // Fast path: when `WORD_FAST_CLOCK` points to a running `tsc::FastClock` (`paused == u64::MAX`),
        // compute `(((rdtsc - base_tsc) * mult) >> 32) - sub_ticks` inline with zero stack frame,
        // zero XMM/MXCSR save/restore, and zero Rust FFI call.
        code.extend([0x51, 0x52]); // PUSH RCX; PUSH RDX
        table(&mut code, &[0x49, 0x8b, 0x8f], WORD_FAST_CLOCK); // MOV RCX, [R15 + WORD_FAST_CLOCK]
        code.extend([0x48, 0x85, 0xc9]); // TEST RCX, RCX
        code.extend([0x74, 0]); // JZ .slow
        let jz_null = code.len() - 1;
        code.extend([0x48, 0x83, 0x39, 0xff]); // CMP QWORD PTR [RCX + 0], -1
        code.extend([0x75, 0]); // JNE .slow
        let jne_paused = code.len() - 1;
        code.extend([0x0f, 0x31]); // RDTSC -> EDX:EAX
        code.extend([0x48, 0xc1, 0xe2, 0x20]); // SHL RDX, 32
        code.extend([0x48, 0x09, 0xd0]); // OR RAX, RDX
        code.extend([0x48, 0x2b, 0x41, 0x08]); // SUB RAX, [RCX + 8] (base_tsc)
        code.extend([0x72, 0]); // JC .slow
        let jc_base = code.len() - 1;
        code.extend([0x48, 0xf7, 0x61, 0x10]); // MUL QWORD PTR [RCX + 16] (mult -> RDX:RAX)
        code.extend([0x48, 0x0f, 0xac, 0xd0, 0x20]); // SHRD RAX, RDX, 32
        code.extend([0x48, 0x2b, 0x41, 0x18]); // SUB RAX, [RCX + 24] (sub_ticks)
        code.extend([0x72, 0]); // JC .slow
        let jc_sub = code.len() - 1;
        code.extend([0x5a, 0x59, 0xc3]); // POP RDX; POP RCX; RET
        let slow = code.len();
        for patch in [jz_null, jne_paused, jc_base, jc_sub] {
            code[patch] = u8::try_from(slow - (patch + 1)).expect("short jump fits rel8");
        }
        code.extend([0x5a, 0x59]); // POP RDX; POP RCX
        code.extend([0x57, 0x56]); // PUSH RDI and RSI
        code.extend([0x48, 0x81, 0xec, 0xe0, 0, 0, 0]); // SUB RSP, 224
        keep(&mut code, false);
        table(&mut code, &[0x41, 0x0f, 0xae, 0x9f], WORD_MXCSR);
        table(&mut code, &[0x41, 0x0f, 0xae, 0x97], WORD_MXCSR + 1);
        table(&mut code, &[0x49, 0x8b, 0xbf], WORD_CORE); // MOV RDI, [R15 + WORD_CORE]
        table(&mut code, &[0x41, 0xff, 0x97], WORD_TICKS); // CALL [R15 + WORD_TICKS]
        table(&mut code, &[0x41, 0x0f, 0xae, 0x97], WORD_MXCSR);
        keep(&mut code, true);
        code.extend([0x48, 0x81, 0xc4, 0xe0, 0, 0, 0]); // ADD RSP, 224
        code.extend([0x5e, 0x5f, 0xc3]); // POP RSI, POP RDI, RET
        start
    };
    // Return-stack mismatch from `go_back()`: check 1-2 frames deeper on the host stack so a
    // single unmatched call or frame skip self-heals the host RSB instead of poisoning every
    // subsequent `RET` for the rest of the slice, then fall back to the `WORD_ENTRIES` table.
    let look_up = code.len();
    // Depth 1: if RSP + 32 < [R15 + WORD_STACK] && [RSP + 24] == RDX => ADD RSP, 16; RET 8
    code.extend([0x48, 0x8d, 0x44, 0x24, 0x20]); // LEA RAX, [RSP + 32]
    table(&mut code, &[0x49, 0x3b, 0x87], WORD_STACK); // CMP RAX, [R15 + WORD_STACK]
    code.extend([0x73, 0]); // JAE .hash
    let jae_d1 = code.len() - 1;
    code.extend([0x48, 0x3b, 0x54, 0x24, 0x18]); // CMP RDX, [RSP + 24]
    code.extend([0x75, 7]); // JNE +7 (over ADD RSP, 16; RET 8)
    code.extend([0x48, 0x83, 0xc4, 0x10, 0xc2, 0x08, 0x00]); // ADD RSP, 16; RET 8
    // Depth 2: if RSP + 48 < [R15 + WORD_STACK] && [RSP + 40] == RDX => ADD RSP, 32; RET 8
    code.extend([0x48, 0x8d, 0x44, 0x24, 0x30]); // LEA RAX, [RSP + 48]
    table(&mut code, &[0x49, 0x3b, 0x87], WORD_STACK); // CMP RAX, [R15 + WORD_STACK]
    code.extend([0x73, 0]); // JAE .hash
    let jae_d2 = code.len() - 1;
    code.extend([0x48, 0x3b, 0x54, 0x24, 0x28]); // CMP RDX, [RSP + 40]
    code.extend([0x75, 7]); // JNE +7
    code.extend([0x48, 0x83, 0xc4, 0x20, 0xc2, 0x08, 0x00]); // ADD RSP, 32; RET 8
    let hash_start = code.len();
    for patch in [jae_d1, jae_d2] {
        code[patch] = u8::try_from(hash_start - (patch + 1)).expect("short jump fits rel8");
    }
    // As in `look_up`: MOV EAX, EDX, SHL and AND EAX, CMP RDX, JNE, and JMP.
    code.extend([0x8b, 0xc2, 0xc1, 0xe0, 2, 0x25]);
    code.extend((16 * ENTRIES as u32 - 16).to_le_bytes());
    let entry = Block::table(WORD_ENTRIES).offset;
    code.extend([0x49, 0x3b, 0x94, 0x07]);
    code.extend(entry.to_le_bytes());
    code.extend([0x0f, 0x85]);
    code.extend((miss as i32 - (code.len() as i32 + 4)).to_le_bytes());
    code.extend([0x41, 0xff, 0xa4, 0x07]);
    code.extend((entry + 8).to_le_bytes());
    while !code.len().is_multiple_of(16) {
        code.push(0);
    }
    let rsqrte_lut = code.len();
    for idx in 0..256_u32 {
        let exp_odd = idx >> 7;
        let frac7 = idx & 0x7f;
        let scaled = if exp_odd == 0 { 0x100 | (frac7 << 1) } else { 0x80 | frac7 };
        let val = (nx2_cpu::reciprocal_root(scaled) & 0xff) << 15;
        code.extend(val.to_le_bytes());
    }
    let recpe_lut = code.len();
    for idx in 0..256_u32 {
        let val = (nx2_cpu::reciprocal(0x100 | idx) & 0xff) << 15;
        code.extend(val.to_le_bytes());
    }
    Shared { code, back, outside, atomic, ticks, miss, look_up, rsqrte_lut, recpe_lut }
}

/// ADD RDI, -[`AHEAD`]: the start of the context, for a function.
const CONTEXT: [u8; 4] = [0x48, 0x83, 0xc7, 0x80];

impl Deref for Block {
    type Target = Assembler;
    fn deref(&self) -> &Assembler {
        &self.asm
    }
}

impl DerefMut for Block {
    fn deref_mut(&mut self) -> &mut Assembler {
        &mut self.asm
    }
}

impl Block {
    fn new(trace: &Trace, around: Around) -> Self {
        Self {
            asm: Assembler { code: Vec::with_capacity(trace.steps.len() * 32 + 64) },
            near: None,
            around,
            held: Registers::default(),
            pinned: 0,
            pinned_vectors: 0,
            used: Used::default(),
            fixed: false,
            fixed_regs: 0,
            fixed_vector_regs: 0,
            in_arithmetic: false,
            known: [None; 64],
            next: None,
            now: 0,
            length: trace.steps.len(),
            flags: Flags::Memory,
            wanted: (true, true),
            pc: trace.steps.first().map_or(0, |step| step.pc),
            links: Vec::new(),
            places: Vec::new(),
            checked: 0,
            before: Registers::default(),
            given_up: Vec::new(),
            small: false,
            const_u64: None,
            found_small: None,
            checked_result: 0,
            cold: Vec::new(),
            slow: Vec::new(),
            sides: Vec::new(),
            soft_misses: Vec::new(),
            tlb_refills: Vec::new(),
            cached_tlb: [None; TLB_SLOTS],
            tlb_next: 0,
            last_mention: [u8::MAX; 32],
            last_vec_mention: [u8::MAX; 32],
            save_tlb: Vec::new(),
            coalesce: Vec::new(),
            returns: None,
            again: None,
        }
    }

    /// The position of what comes next, seen from the start of the block.
    fn here(&self) -> i64 {
        let start = if self.near.is_some() { self.around.far } else { 0 };
        start + self.code.len() as i64
    }

    /// Takes the block's instructions from those that may still be done. Gives the end of the jump for when there are too few.
    fn count(&mut self) -> i64 {
        let length = self.length as i32;
        let short = i8::try_from(length).is_ok();
        self.rm(0, false, if short { 0x83 } else { 0x81 }, 5, Self::table(WORD_BUDGET), false);
        if short {
            self.byte(length as u8);
        } else {
            self.code.extend(length.to_le_bytes());
        }
        self.code.extend([0x0f, 0x88, 0, 0, 0, 0]); // JS
        self.here()
    }

    /// Instructions that were counted, and are not done. Changes the host's flags.
    fn give_back(&mut self, count: usize) {
        if count != 0 {
            let value = count as i32;
            let short = i8::try_from(value).is_ok();
            self.rm(0, false, if short { 0x83 } else { 0x81 }, 0, Self::table(WORD_BUDGET), false);
            if short {
                self.byte(value as u8);
            } else {
                self.code.extend(value.to_le_bytes());
            }
        }
    }

    /// The end of a jump or a call that goes to `position`.
    fn distance(&mut self, position: i64) {
        let distance = position - (self.here() + 4);
        self.code.extend((distance as i32).to_le_bytes());
    }

    /// The jump that ends at `from` goes to what comes next.
    fn arrive(&mut self, from: i64) {
        let distance = (self.here() - from) as i32;
        // All of them are in the body.
        let code = self.near.as_mut().unwrap_or(&mut self.asm.code);
        let from = from as usize;
        code[from - 4..from].copy_from_slice(&distance.to_le_bytes());
    }

    /// All but the links' stubs. A loop has all registers of `used` loaded before it starts, and written back when it ends.
    fn body(&mut self, trace: &Trace, used: Option<Used>) {
        // Precompute base-relative memory-op metadata for coalescing, `save_tlb`, and `loop_tlb`.
        #[derive(Clone, Copy)]
        struct CoalesceOp {
            base: u32,
            offset: i32,
            span: u32,
            is_write: bool,
            /// `Some((true, change))` = pre-indexed writeback, `Some((false, change))` = post-indexed.
            writeback: Option<(bool, i32)>,
            /// Whether this op loads into its own `base` GPR (can end a group, cannot lead one).
            loads_into_base: bool,
        }
        let coalesce_op = |step: &Step| -> Option<CoalesceOp> {
            if step.const_u64.is_some() {
                return None;
            }
            let w = step.word;
            let n = bits(w, 5, 5);
            let base = if n == 31 { REG_SP as u32 } else { n };
            let (offset, span, is_write, writeback, loads_into_base) = match step.op {
                Op::LdStUnsigned => {
                    let scale = bits(w, 30, 2);
                    let is_write = bits(w, 22, 2) == 0;
                    let d = bits(w, 0, 5);
                    (
                        (bits(w, 10, 12) << scale) as i32,
                        1u32 << scale,
                        is_write,
                        None,
                        !is_write && d < 31 && d == base,
                    )
                }
                Op::LdStUnscaled => {
                    let scale = bits(w, 30, 2);
                    let is_write = bits(w, 22, 2) == 0;
                    let d = bits(w, 0, 5);
                    (
                        sign_extend(bits(w, 12, 9), 9) as i32,
                        1u32 << scale,
                        is_write,
                        None,
                        !is_write && d < 31 && d == base,
                    )
                }
                Op::LdStIndexed => {
                    let scale = bits(w, 30, 2);
                    let change = sign_extend(bits(w, 12, 9), 9) as i32;
                    let pre = bit(w, 11);
                    let is_write = bits(w, 22, 2) == 0;
                    let d = bits(w, 0, 5);
                    (
                        if pre { change } else { 0 },
                        1u32 << scale,
                        is_write,
                        Some((pre, change)),
                        !is_write && d < 31 && d == base,
                    )
                }
                Op::Pair => {
                    let kind = bits(w, 30, 2);
                    let size = if kind == 2 { 3 } else { 2 };
                    let mode = bits(w, 23, 2);
                    let change = (sign_extend(bits(w, 15, 7), 7) << size) as i32;
                    let is_write = !bit(w, 22);
                    let d = bits(w, 0, 5);
                    let second = bits(w, 10, 5);
                    let wb = match mode {
                        1 => Some((false, change)),
                        3 => Some((true, change)),
                        _ => None,
                    };
                    (
                        if mode == 1 { 0 } else { change },
                        2u32 << size,
                        is_write,
                        wb,
                        !is_write && ((d < 31 && d == base) || (second < 31 && second == base)),
                    )
                }
                Op::LdStSimdUnsigned => {
                    let scale = bits(w, 23, 1) << 2 | bits(w, 30, 2);
                    ((bits(w, 10, 12) << scale) as i32, 1u32 << scale, !bit(w, 22), None, false)
                }
                Op::LdStSimdUnscaled => {
                    let scale = bits(w, 23, 1) << 2 | bits(w, 30, 2);
                    (sign_extend(bits(w, 12, 9), 9) as i32, 1u32 << scale, !bit(w, 22), None, false)
                }
                Op::LdStSimdIndexed => {
                    let scale = bits(w, 23, 1) << 2 | bits(w, 30, 2);
                    let change = sign_extend(bits(w, 12, 9), 9) as i32;
                    let pre = bit(w, 11);
                    (
                        if pre { change } else { 0 },
                        1u32 << scale,
                        !bit(w, 22),
                        Some((pre, change)),
                        false,
                    )
                }
                Op::PairSimd => {
                    let size = 4u32 << bits(w, 30, 2);
                    let mode = bits(w, 23, 2);
                    let change = sign_extend(bits(w, 15, 7), 7) as i32 * size as i32;
                    let wb = match mode {
                        1 => Some((false, change)),
                        3 => Some((true, change)),
                        _ => None,
                    };
                    (if mode == 1 { 0 } else { change }, 2 * size, !bit(w, 22), wb, false)
                }
                _ => return None,
            };
            Some(CoalesceOp { base, offset, span, is_write, writeback, loads_into_base })
        };
        let step_may_write_gpr = |step: &Step, guest: u32| -> bool {
            let w = step.word;
            if guest == REG_SP as u32 {
                return (matches!(step.op, Op::AddSubImm | Op::AddSubExt | Op::LogicImm)
                    && bits(w, 0, 5) == 31)
                    || (matches!(
                        step.op,
                        Op::LdStIndexed
                            | Op::Pair
                            | Op::LdStSimdIndexed
                            | Op::PairSimd
                            | Op::Structures
                            | Op::StructureElement
                    ) && bits(w, 5, 5) == 31);
            }
            match step.op {
                Op::LdStUnsigned | Op::LdStUnscaled | Op::LdStReg => {
                    bits(w, 22, 2) != 0 && bits(w, 0, 5) == guest
                }
                Op::LdStIndexed => {
                    (bits(w, 22, 2) != 0 && bits(w, 0, 5) == guest) || bits(w, 5, 5) == guest
                }
                Op::Pair => {
                    (bit(w, 22) && (bits(w, 0, 5) == guest || bits(w, 10, 5) == guest))
                        || (bits(w, 23, 2) & 1 == 1 && bits(w, 5, 5) == guest)
                }
                Op::LdStSimdUnsigned | Op::LdStSimdUnscaled | Op::LdStSimdReg | Op::LdrLitSimd => {
                    false
                }
                Op::LdStSimdIndexed => bits(w, 5, 5) == guest,
                Op::PairSimd => bits(w, 23, 2) & 1 == 1 && bits(w, 5, 5) == guest,
                Op::Structures | Op::StructureElement => bits(w, 5, 5) == guest,
                Op::Hint | Op::Prfm | Op::Clrex => false,
                _ => bits(w, 0, 5) == guest,
            }
        };

        // Plan straight-line same-base memory coalescing groups.
        const MAX_COALESCE_SPAN: u32 = 1024;
        self.coalesce.clear();
        self.coalesce.resize(trace.steps.len(), CoalesceRole::None);
        let mut scratch_used = vec![false; trace.steps.len()];
        let mut members: Vec<(usize, i32, bool)> = Vec::new();
        for i in 0..trace.steps.len() {
            if self.coalesce[i] != CoalesceRole::None {
                continue;
            }
            let Some(op0) = coalesce_op(&trace.steps[i]) else { continue };
            if op0.loads_into_base || matches!(op0.writeback, Some((false, _))) {
                continue;
            }
            let base_shift = match op0.writeback {
                Some((true, change)) => change,
                _ => 0,
            };
            members.clear();
            members.push((i, op0.offset, false));
            let mut min_off = op0.offset;
            let mut max_end = match op0.offset.checked_add(op0.span as i32) {
                Some(end) => end,
                None => continue,
            };
            let mut group_write = op0.is_write;
            let mut clobbered = false;
            let mut past_branch = false;
            let is_inlined_call = |idx: usize| -> bool {
                let calls = |s: &Step| match s.op {
                    Op::B => bit(s.word, 31),
                    Op::BranchReg => bits(s.word, 21, 2) != 0 || s.const_u64.is_none(),
                    _ => false,
                };
                let other = (idx + 1..trace.steps.len()).find(|&m| calls(&trace.steps[m]));
                other.is_some_and(|m| {
                    trace.steps[m].op == Op::BranchReg
                        && bits(trace.steps[m].word, 21, 2) == 2
                        && m + 1 < trace.steps.len()
                })
            };
            for j in i + 1..trace.steps.len() {
                let s = &trace.steps[j];
                if matches!(
                    s.op,
                    Op::Svc
                        | Op::Brk
                        | Op::Barrier
                        | Op::Ldar
                        | Op::Stlr
                        | Op::DcClean
                        | Op::Structures
                        | Op::StructureElement
                ) || (s.op == Op::BranchReg
                    && s.const_u64.is_none()
                    && j + 1 == trace.steps.len())
                    || (((s.op == Op::B && bit(s.word, 31))
                        || (s.op == Op::BranchReg
                            && s.const_u64.is_some()
                            && bits(s.word, 21, 2) == 1))
                        && (op0.base == 30 || !is_inlined_call(j)))
                    || ATOMIC.contains(&s.op)
                {
                    break;
                }
                if (s.op == Op::B && !bit(s.word, 31))
                    || (s.op == Op::BranchReg && bits(s.word, 21, 2) != 1)
                {
                    // Unconditional non-call branch, folded BR, or inlined RET emits no host code.
                    continue;
                }
                if (s.op == Op::B && bit(s.word, 31))
                    || (s.op == Op::BranchReg && bits(s.word, 21, 2) == 1)
                {
                    // Inlined leaf BL/BLR (op0.base != 30): writes X30 and may clobber RCX.
                    clobbered = true;
                    continue;
                }
                if matches!(s.op, Op::BCond | Op::Cbz | Op::Tbz) {
                    // Forward conditional branch inlined into the trace: keep scanning along the
                    // hot path without upgrading a read-only group to write permission.
                    past_branch = true;
                    clobbered = true;
                    continue;
                }
                if self.coalesce[j] == CoalesceRole::None
                    && let Some(op_j) = coalesce_op(s)
                    && op_j.base == op0.base
                {
                    if matches!(op_j.writeback, Some((true, _))) {
                        break;
                    }
                    if past_branch && op_j.is_write && !group_write {
                        if op_j.loads_into_base || op_j.writeback.is_some() {
                            break;
                        }
                        clobbered = true;
                        continue;
                    }
                    let Some(eff_off) = base_shift.checked_add(op_j.offset) else { break };
                    let Some(eff_end) = eff_off.checked_add(op_j.span as i32) else { break };
                    let new_min = min_off.min(eff_off);
                    let new_max = max_end.max(eff_end);
                    let Some(new_span_i) = new_max.checked_sub(new_min) else { break };
                    let new_span = new_span_i as u32;
                    if new_span > MAX_COALESCE_SPAN {
                        if op_j.loads_into_base || op_j.writeback.is_some() {
                            break;
                        }
                        clobbered = true;
                        continue;
                    }
                    min_off = new_min;
                    max_end = new_max;
                    group_write |= op_j.is_write;
                    members.push((j, eff_off, clobbered));
                    clobbered = false;
                    if op_j.loads_into_base || op_j.writeback.is_some() {
                        break;
                    }
                    continue;
                }
                if step_may_write_gpr(s, op0.base) {
                    break;
                }
                clobbered = true;
            }
            if members.len() < 2 {
                continue;
            }
            let mut needs_spill = members[1..].iter().any(|&(_, _, reload)| reload);
            if needs_spill {
                let last_j = members.last().expect("len >= 2").0;
                if scratch_used[i..=last_j].iter().any(|&b| b) {
                    // `WORD_SCRATCH` is busy across this span; keep any adjacent prefix that
                    // needs no reload.
                    let adj_len =
                        members[1..].iter().take_while(|&&(_, _, reload)| !reload).count() + 1;
                    if adj_len < 2 {
                        continue;
                    }
                    members.truncate(adj_len);
                    needs_spill = false;
                    // Recompute exact min/max/write for the truncated prefix.
                    min_off = i32::MAX;
                    max_end = i32::MIN;
                    group_write = false;
                    for &(idx, eff_off, _) in &members {
                        let op = coalesce_op(&trace.steps[idx]).expect("coalesce member");
                        min_off = min_off.min(eff_off);
                        max_end = max_end.max(eff_off + op.span as i32);
                        group_write |= op.is_write;
                    }
                }
            }
            let group_span = (max_end - min_off) as u32;
            self.coalesce[i] = CoalesceRole::Leader {
                min_off,
                group_span,
                group_write,
                self_delta: members[0].1 - min_off,
                spill_rcx: needs_spill,
            };
            for &(idx, eff_off, reload_rcx) in &members[1..] {
                self.coalesce[idx] =
                    CoalesceRole::Follower { self_delta: eff_off - min_off, reload_rcx };
            }
            if needs_spill {
                let last_j = members.last().expect("len >= 2").0;
                for slot in &mut scratch_used[i..=last_j] {
                    *slot = true;
                }
            }
        }

        // Precompute `(base_guest, is_write, span)` for non-follower base-relative memory ops.
        let mem_info =
            |coalesce: &[CoalesceRole], idx: usize, step: &Step| -> Option<(u32, bool, u32)> {
                match coalesce[idx] {
                    CoalesceRole::Follower { .. } => return None,
                    CoalesceRole::Leader { group_span, group_write, .. } => {
                        let op = coalesce_op(step)?;
                        return Some((op.base, group_write, group_span));
                    }
                    CoalesceRole::None => {}
                }
                if let Some(op) = coalesce_op(step) {
                    return Some((op.base, op.is_write, op.span));
                }
                if matches!(step.op, Op::Structures | Op::StructureElement) {
                    let n = bits(step.word, 5, 5);
                    return Some((
                        if n == 31 { REG_SP as u32 } else { n },
                        !bit(step.word, 22),
                        structure_size(step.op, step.word),
                    ));
                }
                None
            };
        // Conservative last-mention step per guest GPR (0..31, 31 = SP) and vector (0..31)
        // for dead-first register eviction.
        self.last_mention = [0; 32];
        self.last_vec_mention = [0; 32];
        for (i, step) in trace.steps.iter().enumerate() {
            let idx = i as u8;
            let w = step.word;
            let touches_vec = is_vector(step.op)
                || matches!(
                    step.op,
                    Op::LdStSimdIndexed
                        | Op::LdStSimdReg
                        | Op::LdStSimdUnscaled
                        | Op::LdStSimdUnsigned
                        | Op::LdrLitSimd
                        | Op::PairSimd
                        | Op::Structures
                        | Op::StructureElement
                );
            for field in [0, 5, 10, 16] {
                let reg = bits(w, field, 5) as usize;
                self.last_mention[reg] = idx;
                if touches_vec {
                    self.last_vec_mention[reg] = idx;
                }
            }
            if matches!(step.op, Op::B | Op::BranchReg) {
                self.last_mention[30] = idx;
            } else if matches!(step.op, Op::Structures | Op::StructureElement) {
                let d = bits(w, 0, 5) as usize;
                for k in 1..4 {
                    self.last_vec_mention[(d + k) & 31] = idx;
                }
            } else if step.op == Op::Table {
                let n = bits(w, 5, 5) as usize;
                for k in 1..4 {
                    self.last_vec_mention[(n + k) & 31] = idx;
                }
            }
        }
        self.save_tlb.clear();
        self.save_tlb.resize(trace.steps.len(), false);
        for (i, step) in trace.steps.iter().enumerate() {
            let Some((base, _, _)) = mem_info(&self.coalesce, i, step) else { continue };
            for (j, later) in trace.steps.iter().enumerate().skip(i + 1) {
                if matches!(later.op, Op::Barrier | Op::Ldar | Op::Stlr | Op::Svc | Op::Brk)
                    || ATOMIC.contains(&later.op)
                {
                    break;
                }
                if mem_info(&self.coalesce, j, later).is_some_and(|(b, _, _)| b == base) {
                    self.save_tlb[i] = true;
                    break;
                }
            }
        }
        // Which flags are wanted, from the end.
        let mut wanted = vec![trace.flags; trace.steps.len() + 1];
        for (n, step) in trace.steps.iter().enumerate().rev() {
            let conditional = jump(step).is_some_and(|(_, conditional)| conditional);
            // Loads/stores do not read NZCV; if every path after `n` overwrites NZCV before
            // reading it (`!wanted[n + 1]`), a fault resuming at `n + 1` never observes old NZCV.
            let reads = reads_flags(step.op)
                || (trace.exact && can_fault(step.op))
                || conditional && step.flags;
            wanted[n] = reads || wanted[n + 1] && !writes_flags(step.op, step.word);
        }
        let start = self.pc;
        // Time that is up: go back before anything is done.
        let late = self.count();
        let often = self.around.tally.map(|tally| {
            self.code.extend([0xff, 0x0d]); // DEC and JS
            self.distance(tally);
            self.code.extend([0x0f, 0x88, 0, 0, 0, 0]);
            self.here()
        });
        let mut loop_tlb: [Option<CachedTlb>; TLB_SLOTS] = [None; TLB_SLOTS];
        if let Some(Used { general, vectors, unsafe_base_writes, gpr_hits, vec_hits }) = used {
            self.fixed = true;
            let mut gprs: Vec<u32> = (0..64).filter(|&g| general.0 >> g & 1 == 1).collect();
            let keep_gprs = if gprs.len() <= POOL.len() {
                gprs.len()
            } else {
                // Keep top 5 hottest GPRs pinned and leave 4 dynamic slots in `POOL[5..9]`.
                gprs.sort_by(|&a, &b| gpr_hits[b as usize].cmp(&gpr_hits[a as usize]));
                5
            };
            for (&reg, &guest) in POOL.iter().zip(gprs.iter().take(keep_gprs)) {
                let changed = general.1 >> guest & 1 == 1;
                self.held.general[reg as usize] = Some(Held { guest, changed, used: 0 });
                self.fixed_regs |= 1 << reg;
            }
            let mut vecs: Vec<u32> = (0..32).filter(|&v| vectors.0 >> v & 1 == 1).collect();
            let keep_vecs = if vecs.len() <= VECTORS.len() {
                vecs.len()
            } else {
                // Keep top 8 hottest vector regs pinned and leave 4 dynamic slots in `VECTORS[8..12]`.
                vecs.sort_by(|&a, &b| vec_hits[b as usize].cmp(&vec_hits[a as usize]));
                8
            };
            for (&reg, &guest) in VECTORS.iter().zip(vecs.iter().take(keep_vecs)) {
                let changed = vectors.1 >> guest & 1 == 1;
                self.held.vectors[reg as usize] =
                    Some(HeldVector { guest, changed, used: 0, size: 16 });
                self.fixed_vector_regs |= 1 << reg;
            }
            self.load_all();
            // Pre-allocate up to `TLB_SLOTS` loop-invariant software-TLB slots for base registers
            // that are never overwritten by non-base-update ops inside a barrier/call-free loop.
            // Inlined leaf `BL ... RET` pairs never leave the loop on the hot path.
            let has_barrier_or_call = trace.steps.iter().enumerate().any(|(idx, step)| {
                let calls = |s: &Step| match s.op {
                    Op::B => bit(s.word, 31),
                    Op::BranchReg => bits(s.word, 21, 2) != 0 || s.const_u64.is_none(),
                    _ => false,
                };
                let is_call = (step.op == Op::B && bit(step.word, 31))
                    || (step.op == Op::BranchReg
                        && step.const_u64.is_some()
                        && bits(step.word, 21, 2) == 1);
                matches!(step.op, Op::Barrier | Op::Ldar | Op::Stlr | Op::Svc | Op::Brk)
                    || ATOMIC.contains(&step.op)
                    || (step.op == Op::BranchReg
                        && step.const_u64.is_none()
                        && idx + 1 == trace.steps.len())
                    || (is_call && {
                        let other = (idx + 1..trace.steps.len()).find(|&m| calls(&trace.steps[m]));
                        !other.is_some_and(|m| {
                            trace.steps[m].op == Op::BranchReg
                                && bits(trace.steps[m].word, 21, 2) == 2
                                && m + 1 < trace.steps.len()
                        })
                    })
            });
            if !has_barrier_or_call {
                // Entries: (guest, is_write, hits, max_span) — share one writable slot across
                // reads and writes of the same base register (`TABLE_FAST_WRITE` implies read).
                let mut candidates: Vec<(u32, bool, u32, u32)> = Vec::new();
                for (idx, step) in trace.steps.iter().enumerate() {
                    let Some((guest, is_write, span)) = mem_info(&self.coalesce, idx, step) else {
                        continue;
                    };
                    if (unsafe_base_writes >> guest) & 1 != 0 || span > 4096 {
                        continue;
                    }
                    if let Some(entry) = candidates.iter_mut().find(|e| e.0 == guest) {
                        entry.1 |= is_write;
                        entry.2 += 1;
                        entry.3 = entry.3.max(span);
                    } else {
                        candidates.push((guest, is_write, 1, span));
                    }
                }
                candidates.sort_by_key(|a| std::cmp::Reverse(a.2));
                let take = candidates.len().min(TLB_SLOTS);
                if take > 0 {
                    self.rr(false, 0x31, RAX, RAX); // XOR EAX, EAX -> 0 (invalid limit)
                    for (slot_idx, &(guest, is_write, _, max_span)) in
                        candidates.iter().take(take).enumerate()
                    {
                        self.rm(
                            0,
                            true,
                            0x89,
                            RAX,
                            Self::table(WORD_TLB_BASE + TLB_STRIDE * slot_idx + 2),
                            false,
                        );
                        loop_tlb[slot_idx] = Some(CachedTlb {
                            guest,
                            writable: is_write,
                            loop_limit: Some(4097 - u64::from(max_span)),
                        });
                    }
                }
            }
        }
        let head = self.here();
        self.cached_tlb = loop_tlb;
        let (mut end, mut over) = (Some(start), None);
        for (n, step) in trace.steps.iter().enumerate() {
            (self.pinned, self.pinned_vectors) = (0, 0);
            (self.now, self.wanted) = (n, (wanted[n], wanted[n + 1]));
            (self.pc, self.small, self.const_u64) = (step.pc, step.small, step.const_u64);
            let next = trace.steps.get(n + 1).map(|step| step.pc);
            self.next = trace.steps.get(n + 1).map(|step| step.word);
            end = Some(step.pc.wrapping_add(4));
            if step.op == Op::BranchReg
                && let Some(target) = step.const_u64
            {
                if bits(step.word, 21, 2) == 1 {
                    let (link, next_pc) = (self.result(30), step.pc.wrapping_add(4));
                    self.number(link, next_pc);
                    let calls = |s: &Step| match s.op {
                        Op::B => bit(s.word, 31),
                        Op::BranchReg => bits(s.word, 21, 2) != 0 || s.const_u64.is_none(),
                        _ => false,
                    };
                    let other = (n + 1..trace.steps.len()).find(|&m| calls(&trace.steps[m]));
                    if other.is_some_and(|m| {
                        trace.steps[m].op == Op::BranchReg
                            && bits(trace.steps[m].word, 21, 2) == 2
                            && m + 1 < trace.steps.len()
                    }) {
                        self.returns = Some(next_pc);
                    } else {
                        self.call(link, next_pc);
                    }
                }
                end = Some(target);
                continue;
            }
            let Some((target, conditional)) = jump(step) else {
                if step.op == Op::BranchReg && next.is_some() {
                    // It returns to a call in this block.
                    self.returns = None;
                } else if self.instruction(step.op, step.word) {
                    end = None;
                }
                continue;
            };
            if !conditional {
                if step.op == Op::B && bit(step.word, 31) {
                    let (link, next) = (self.result(30), step.pc.wrapping_add(4));
                    self.number(link, next);
                    // Whether the next one of these is its return, with the program going on behind it in this block.
                    let calls = |step: &Step| match step.op {
                        Op::B => bit(step.word, 31),
                        Op::BranchReg => bits(step.word, 21, 2) != 0 || step.const_u64.is_none(),
                        _ => false,
                    };
                    let other = (n + 1..trace.steps.len()).find(|&m| calls(&trace.steps[m]));
                    if other.is_some_and(|m| {
                        trace.steps[m].op == Op::BranchReg
                            && bits(trace.steps[m].word, 21, 2) == 2
                            && m + 1 < trace.steps.len()
                    }) {
                        self.returns = Some(next);
                    } else {
                        self.call(link, next);
                    }
                }
                end = Some(target);
                continue;
            }
            let holds = self.holds(step.op, step.word);
            if self.fixed && next.is_none() {
                self.side(holds ^ 1, step.pc.wrapping_add(4), trace.flags);
                end = Some(target);
            } else if step.follows {
                self.side(holds ^ 1, step.pc.wrapping_add(4), step.flags);
                end = Some(target);
            } else {
                self.side(holds, target, step.flags);
            }
        }
        if let Some(end) = end {
            if self.fixed {
                // It starts with the flags in the context.
                let last = trace.steps.last().expect("a loop has a jump");
                let conditional = jump(last).is_some_and(|(_, conditional)| conditional);
                if if conditional { last.flags } else { trace.flags } {
                    self.save_flags();
                }
                self.flags = Flags::Memory;
                for reg in POOL {
                    if (self.fixed_regs >> reg & 1) == 0 {
                        self.write_back(reg);
                        self.held.general[reg as usize] = None;
                    }
                }
                for reg in VECTORS {
                    if (self.fixed_vector_regs >> reg & 1) == 0 {
                        self.write_vector_back(reg);
                        self.held.vectors[reg as usize] = None;
                    }
                }
                let late = self.count();
                self.go_on(start);
                over = Some((late, head, self.links.len() - 1));
            } else {
                if !trace.flags {
                    self.flags = Flags::Memory;
                }
                self.flush();
                self.go_on(end);
            }
        }
        self.near = Some(std::mem::take(&mut self.code));
        if let Some((late, head, link)) = over {
            // Other cores see it when the block is taken away, as with all links.
            self.again = Some(Again { link, head, out: self.here() });
            self.arrive(late);
            self.give_back(self.length);
            self.flush();
            self.go_on(start);
        }
        for (n, side) in std::mem::take(&mut self.sides).into_iter().enumerate() {
            self.arrive(side.from);
            (self.held, self.flags) = (side.held, side.flags);
            self.flush();
            self.give_back(side.left);
            if let Some(tally) = self.around.tally {
                self.code.extend([0xff, 0x05]); // INC
                self.distance(tally + 4 * (n as i64 + 1));
            }
            if let Some(next) = side.returns {
                self.number(RAX, next);
                self.call(RAX, next);
            }
            self.go_on(side.target);
        }
        self.cold_code();
        self.slow_code();
        for refill in std::mem::take(&mut self.tlb_refills) {
            self.arrive(refill.from);
            if refill.offset == 0 {
                self.mov(true, RCX, refill.ea_base);
            } else {
                self.lea(
                    true,
                    RCX,
                    Address { base: refill.ea_base, index: None, offset: refill.offset },
                );
            }
            let mut from_cross: Option<i64> = None;
            self.mov(true, RDX, RCX);
            self.shift(true, 5, RDX, 12);
            self.ri(true, 7, RDX, 1 << (ADDRESS_BITS - 12));
            self.code.extend([0x0f, 0x83, 0, 0, 0, 0]); // JAE miss
            let from_range = self.code.len() as i64;
            self.ri(false, 4, RCX, 0xfff); // AND ECX, 0xfff
            if refill.span > 1 {
                self.ri(false, 7, RCX, (4096 - refill.span) as i32); // CMP ECX, 4096 - span
                self.code.extend([0x0f, 0x87, 0, 0, 0, 0]); // JA miss
                from_cross = Some(self.code.len() as i64);
            }
            self.rm(0, true, 0x8b, RAX, Self::table(WORD_FAST_TABLE), false);
            self.rm(
                0,
                true,
                0x8b,
                RAX,
                Address { base: RAX, index: Some((RDX, 3)), offset: 0 },
                false,
            );
            let from_perm = if refill.is_write {
                self.opcode(0, true, 0x0fba, 0, 0, RAX, false);
                self.byte(0xe0 | RAX);
                self.byte(nx2_mem::TABLE_FAST_WRITE_BIT as u8);
                self.code.extend([0x0f, 0x83, 0, 0, 0, 0]); // JNC miss
                self.code.len() as i64
            } else {
                self.rr(true, 0x85, RAX, RAX);
                self.code.extend([0x0f, 0x89, 0, 0, 0, 0]); // JNS miss
                self.code.len() as i64
            };
            self.rm(0, true, 0x23, RAX, Self::table(WORD_PADDR_MASK), false);
            self.rr(true, 0x03, RAX, RSI); // ADD RAX, RSI -> host_paddr = RSI + paddr
            if refill.update_slot {
                self.shift(true, 4, RDX, 12); // SHL RDX, 12 -> vbase = ea & !0xfff
                self.rm(
                    0,
                    true,
                    0x89,
                    RDX,
                    Self::table(WORD_TLB_BASE + TLB_STRIDE * refill.slot_idx),
                    false,
                );
                self.rm(
                    0,
                    true,
                    0x89,
                    RAX,
                    Self::table(WORD_TLB_BASE + TLB_STRIDE * refill.slot_idx + 1),
                    false,
                );
                if let Some(limit) = refill.loop_limit {
                    self.number(RDX, limit);
                    self.rm(
                        0,
                        true,
                        0x89,
                        RDX,
                        Self::table(WORD_TLB_BASE + TLB_STRIDE * refill.slot_idx + 2),
                        false,
                    );
                }
            }
            self.rr(true, 0x03, RCX, RAX); // ADD RCX, RAX -> host_addr = RSI + paddr + page_off
            self.byte(0xe9); // JMP rejoin
            self.distance(refill.rejoin);
            let perm_reason = if refill.is_write { 4u64 } else { 3u64 };
            let mut jmp_common = Vec::with_capacity(2);
            let patch_far = |code: &mut Vec<u8>, from: i64| {
                let f = from as usize;
                let d = (code.len() - f) as i32;
                code[f - 4..f].copy_from_slice(&d.to_le_bytes());
            };
            patch_far(&mut self.asm.code, from_range);
            self.number(RAX, EXIT_SOFT_FAULT | (1 << 8));
            self.code.extend([0xe9, 0, 0, 0, 0]);
            jmp_common.push(self.code.len());
            if let Some(fc) = from_cross {
                patch_far(&mut self.asm.code, fc);
                self.emit_cross_page_fast_path(refill.is_write, refill.rejoin, true);
                self.number(RAX, EXIT_SOFT_FAULT | (2 << 8));
                self.code.extend([0xe9, 0, 0, 0, 0]);
                jmp_common.push(self.code.len());
            }
            patch_far(&mut self.asm.code, from_perm);
            self.number(RAX, EXIT_SOFT_FAULT | (perm_reason << 8));
            let common_here = self.code.len();
            for j in jmp_common {
                let d = (common_here - j) as i32;
                self.asm.code[j - 4..j].copy_from_slice(&d.to_le_bytes());
            }
            (self.held, self.flags) = (refill.held, refill.flags);
            self.flush();
            self.give_back(refill.left);
            self.number(RCX, refill.pc);
            self.store_pc(RCX);
            self.byte(0xe9); // JMP back
            self.distance(self.around.back);
        }
        for miss in std::mem::take(&mut self.soft_misses) {
            let perm_reason = if miss.is_write { 4u64 } else { 3u64 };
            let mut jmp_common = Vec::with_capacity(2);
            self.arrive(miss.from_range);
            self.number(RAX, EXIT_SOFT_FAULT | (1 << 8));
            self.code.extend([0xe9, 0, 0, 0, 0]);
            jmp_common.push(self.code.len());
            if let Some(fc) = miss.from_cross {
                self.arrive(fc);
                self.emit_cross_page_fast_path(miss.is_write, miss.rejoin, false);
                self.number(RAX, EXIT_SOFT_FAULT | (2 << 8));
                self.code.extend([0xe9, 0, 0, 0, 0]);
                jmp_common.push(self.code.len());
            }
            self.arrive(miss.from_perm);
            self.number(RAX, EXIT_SOFT_FAULT | (perm_reason << 8));
            let common_here = self.code.len();
            for j in jmp_common {
                let d = (common_here - j) as i32;
                self.asm.code[j - 4..j].copy_from_slice(&d.to_le_bytes());
            }
            (self.held, self.flags) = (miss.held, miss.flags);
            self.flush();
            self.give_back(miss.left);
            self.number(RCX, miss.pc);
            self.store_pc(RCX);
            self.byte(0xe9); // JMP back
            self.distance(self.around.back);
        }
        self.arrive(late);
        self.give_back(self.length);
        self.leave(start, EXIT_LATE);
        if let Some(often) = often {
            self.arrive(often);
            self.give_back(self.length);
            self.leave(start, EXIT_OFTEN);
        }
    }

    /// The host's condition for a conditional jump.
    fn holds(&mut self, op: Op, word: u32) -> u8 {
        let (wide, register) = (bit(word, 31), bits(word, 0, 5));
        if op == Op::BCond {
            return self.condition(bits(word, 0, 4));
        }
        self.clobber();
        let value = self.x(register, RDX);
        if op == Op::Cbz {
            self.rr(wide, 0x85, value, value);
            0x4 | u8::from(bit(word, 24))
        } else {
            self.opcode(0, wide, 0x0fba, 0, 0, value, false); // BT
            self.byte(0xe0 | value & 7);
            self.byte(bits(word, 19, 5) as u8 | u8::from(wide) << 5);
            0x3 ^ u8::from(bit(word, 24))
        }
    }

    /// Goes to `target` when the host's condition holds.
    fn side(&mut self, holds: u8, target: u64, flags: bool) {
        self.code.extend([0x0f, 0x80 | holds, 0, 0, 0, 0]);
        self.sides.push(Side {
            from: self.here(),
            held: self.held,
            flags: if flags { self.flags } else { Flags::Memory },
            target,
            left: self.length - self.now - 1,
            returns: self.returns,
        });
    }

    /// The context at this many bytes from its start.
    fn context(offset: usize) -> Address {
        Address { base: RDI, index: None, offset: offset as i32 - AHEAD as i32 }
    }

    /// A register of the guest in its context.
    fn slot(n: usize) -> Address {
        let offset = match n {
            REG_SP => offset_of!(ThreadContext, sp),
            REG_PC => offset_of!(ThreadContext, pc),
            REG_TPIDR => offset_of!(ThreadContext, tpidr_el0),
            n if n == REG_TPIDR + 1 => offset_of!(ThreadContext, tpidrro_el0),
            _ => offset_of!(ThreadContext, x) + 8 * n,
        };
        Self::context(offset)
    }

    /// A word of the core's table.
    fn table(word: usize) -> Address {
        Address { base: TABLES, index: None, offset: 8 * word as i32 - AHEAD as i32 }
    }

    fn store_pc(&mut self, from: Reg) {
        self.rm(0, true, 0x89, from, Self::slot(REG_PC), false);
    }

    /// The host register for a guest register. Its value is there when `load` is set.
    fn hold(&mut self, guest: u32, load: bool, changed: bool) -> Reg {
        let now = self.now + 1;
        let found = POOL
            .into_iter()
            .find(|&r| matches!(self.held.general[r as usize], Some(held) if held.guest == guest));
        let reg = found.unwrap_or_else(|| {
            let locked = self.pinned | self.fixed_regs;
            let free = POOL.into_iter().filter(|&r| locked >> r & 1 == 0);
            let eviction_key = |&r: &Reg| match self.held.general[r as usize] {
                None => (0u8, 0u8, 0usize),
                Some(held) => {
                    let dead = !self.fixed
                        && (self.last_mention.get(held.guest as usize).copied().unwrap_or(u8::MAX)
                            as usize)
                            <= self.now;
                    if dead { (1, u8::from(held.changed), held.used) } else { (2, 0, held.used) }
                }
            };
            let reg = free.min_by_key(eviction_key).expect("no instruction needs this many");
            self.write_back(reg);
            self.held.general[reg as usize] = Some(Held { guest, changed: false, used: now });
            if load {
                self.rm(0, true, 0x8b, reg, Self::slot(guest as usize), false);
            }
            reg
        });
        self.pinned |= 1 << reg;
        self.used.general.0 |= 1 << guest;
        self.used.gpr_hits[guest as usize] = self.used.gpr_hits[guest as usize].saturating_add(1);
        if changed {
            self.used.general.1 |= 1 << guest;
            self.used.unsafe_base_writes |= 1 << guest;
            self.known[guest as usize] = None;
            self.checked &= !(1 << guest);
            for slot in &mut self.cached_tlb {
                if slot.is_some_and(|c| c.guest == guest) {
                    *slot = None;
                }
            }
        }
        let held = self.held.general[reg as usize].as_mut().expect("it was just set");
        held.used = now;
        held.changed |= changed;
        reg
    }

    fn write_back(&mut self, reg: Reg) {
        if let Some(Held { guest, changed: true, .. }) = self.held.general[reg as usize] {
            self.rm(0, true, 0x89, reg, Self::slot(guest as usize), false);
        }
    }

    /// What follows can fault. Until then the registers are as they are now.
    fn place(&mut self) {
        let held = POOL.map(|reg| match self.held.general[reg as usize] {
            Some(Held { guest, changed: true, .. }) => guest as u8,
            _ => NOTHING,
        });
        let vectors = VECTORS.map(|reg| match self.held.vectors[reg as usize] {
            Some(HeldVector { guest, changed: true, .. }) => guest as u8,
            _ => NOTHING,
        });
        let at = self.code.len() as u32;
        self.places.push(Place {
            at,
            index: self.now as u8,
            held,
            vectors,
            flags: self.flags,
            exchanges: false,
            small: self.small,
        });
    }

    /// Xn or SP as a base address register (bounds and permissions are checked per access by
    /// [`Self::resolve_guest`] via `AddressSpace::fast_table`).
    fn base(&mut self, n: u32) -> Reg {
        self.x_or_sp(n)
    }

    /// Translates guest address `ea_base + offset` (spanning `span` bytes) via the exact 4 KiB
    /// `AddressSpace::fast_table()` software-TLB into a 40-bit guest physical offset in `RCX`,
    /// returning `[RSI + RCX]` where `RSI = phys_base()`.
    ///
    /// On any out-of-range, TBI-tagged, cross-4K-page, unmapped, wrong-permission, write-watched,
    /// or GPU-written page, branches to a cold `EXIT_SOFT_FAULT` stub (or appends to `atomic_from`
    /// for atomic slow paths) with zero host signals or `mprotect` syscalls.
    ///
    /// Clobbers `RAX`, `RCX`, `RDX`, and host flags (flushes live guest flags first).
    /// `ea_base` may be any `POOL` register or `RDX` (never `RAX` or `RCX`).
    /// Cold fast path for accesses crossing a 4 KiB page boundary (`RCX = ea`, `RDX = ea >> 12`):
    /// if both `page` and `page + 1` are in-bounds, allow fast read/write, and map to contiguous
    /// physical pages (`paddr1 == paddr0 + 4096`), computes `RCX = paddr0 | (ea & 0xfff)` and
    /// jumps straight back to `rejoin` without exiting to the interpreter. Otherwise falls through
    /// to the `EXIT_SOFT_FAULT` miss tail.
    fn emit_cross_page_fast_path(&mut self, is_write: bool, rejoin: i64, add_rsi: bool) {
        let mut misses = Vec::with_capacity(4);
        // Ensure `page + 1 < (1 << (ADDRESS_BITS - 12))`.
        self.ri(true, 7, RDX, (1 << (ADDRESS_BITS - 12)) - 1); // CMP RDX, max_page - 1
        self.code.extend([0x0f, 0x83, 0, 0, 0, 0]); // JAE fallthrough
        misses.push(self.code.len());
        self.rm(0, true, 0x8b, RAX, Self::table(WORD_FAST_TABLE), false);
        self.lea(true, RDX, Address { base: RAX, index: Some((RDX, 3)), offset: 0 });
        self.rm(0, true, 0x8b, RAX, Address { base: RDX, index: None, offset: 0 }, false); // entry0
        self.rm(0, true, 0x8b, RDX, Address { base: RDX, index: None, offset: 8 }, false); // entry1
        if is_write {
            self.opcode(0, true, 0x0fba, 0, 0, RAX, false); // BT RAX, 62
            self.byte(0xe0 | RAX);
            self.byte(nx2_mem::TABLE_FAST_WRITE_BIT as u8);
            self.code.extend([0x0f, 0x83, 0, 0, 0, 0]); // JNC fallthrough
            misses.push(self.code.len());
            self.opcode(0, true, 0x0fba, 0, 0, RDX, false); // BT RDX, 62
            self.byte(0xe0 | RDX);
            self.byte(nx2_mem::TABLE_FAST_WRITE_BIT as u8);
            self.code.extend([0x0f, 0x83, 0, 0, 0, 0]); // JNC fallthrough
            misses.push(self.code.len());
        } else {
            self.rr(true, 0x85, RAX, RAX); // TEST RAX, RAX (SF = bit 63)
            self.code.extend([0x0f, 0x89, 0, 0, 0, 0]); // JNS fallthrough
            misses.push(self.code.len());
            self.rr(true, 0x85, RDX, RDX); // TEST RDX, RDX (SF = bit 63)
            self.code.extend([0x0f, 0x89, 0, 0, 0, 0]); // JNS fallthrough
            misses.push(self.code.len());
        }
        self.rm(0, true, 0x23, RAX, Self::table(WORD_PADDR_MASK), false); // paddr0
        self.rm(0, true, 0x23, RDX, Self::table(WORD_PADDR_MASK), false); // paddr1
        self.rr(true, 0x2b, RDX, RAX); // SUB RDX, RAX (paddr1 - paddr0)
        self.ri(true, 7, RDX, 0x1000); // CMP RDX, 0x1000
        self.code.extend([0x0f, 0x85, 0, 0, 0, 0]); // JNE fallthrough
        misses.push(self.code.len());
        self.rr(true, 0x0b, RCX, RAX); // OR RCX, RAX (RCX already holds ea & 0xfff)
        if add_rsi {
            self.rr(true, 0x03, RCX, RSI); // ADD RCX, RSI -> host address
        }
        self.byte(0xe9); // JMP rejoin
        self.distance(rejoin);
        let miss_here = self.code.len();
        for m in misses {
            let d = (miss_here - m) as i32;
            self.asm.code[m - 4..m].copy_from_slice(&d.to_le_bytes());
        }
    }

    #[inline]
    fn clear_tlb(&mut self) {
        self.cached_tlb = [None; TLB_SLOTS];
    }

    fn resolve_guest_into(
        &mut self,
        ea_base: Reg,
        offset: i32,
        span: u32,
        is_write: bool,
        atomic_from: Option<&mut Vec<i64>>,
    ) -> Address {
        debug_assert!(ea_base != RAX && ea_base != RCX);
        debug_assert!((1..=4096).contains(&span));
        self.save_flags();
        let held = self.held;
        let flags = self.flags;
        let base_guest = self.held.general[ea_base as usize].map(|h| h.guest);
        // Cached 4-slot same-base fast path: handles both intra-block cached pages (immediate
        // `4096 - span` check) and loop-invariant slots (memory `limit` check, initialized to `0`
        // before loop `head` so iter 0 always refills safely for all 2^64 possible EAs).
        let tlb_match = if atomic_from.is_none()
            && let Some(guest) = base_guest
        {
            self.cached_tlb
                .iter()
                .enumerate()
                .find_map(|(i, c)| {
                    c.filter(|c| c.guest == guest && c.writable == is_write).map(|c| (i, c))
                })
                .or_else(|| {
                    self.cached_tlb.iter().enumerate().find_map(|(i, c)| {
                        c.filter(|c| c.guest == guest && c.writable && !is_write).map(|c| (i, c))
                    })
                })
        } else {
            None
        };
        if let Some((slot_idx, cached)) = tlb_match {
            if offset == 0 {
                self.mov(true, RCX, ea_base);
            } else {
                self.lea(true, RCX, Address { base: ea_base, index: None, offset });
            }
            self.rm(0, true, 0x2b, RCX, Self::table(WORD_TLB_BASE + TLB_STRIDE * slot_idx), false); // SUB RCX, [VBASE]
            let from = if cached.loop_limit.is_some() {
                self.rm(
                    0,
                    true,
                    0x3b,
                    RCX,
                    Self::table(WORD_TLB_BASE + TLB_STRIDE * slot_idx + 2),
                    false,
                ); // CMP RCX, [LIMIT]
                self.code.extend([0x0f, 0x83, 0, 0, 0, 0]); // JAE far_refill
                self.here()
            } else {
                self.ri(true, 7, RCX, (4096 - span) as i32); // CMP RCX, 4096 - span
                self.code.extend([0x0f, 0x87, 0, 0, 0, 0]); // JA far_refill
                self.here()
            };
            self.rm(
                0,
                true,
                0x03,
                RCX,
                Self::table(WORD_TLB_BASE + TLB_STRIDE * slot_idx + 1),
                false,
            ); // ADD RCX, [HOST_PADDR] -> direct host pointer in RCX
            let rejoin = self.here();
            self.tlb_refills.push(TlbRefill {
                from,
                rejoin,
                ea_base,
                offset,
                span,
                is_write,
                slot_idx,
                update_slot: is_write || !cached.writable,
                loop_limit: cached.loop_limit,
                held,
                flags,
                pc: self.pc,
                left: self.length - self.now,
            });
            return Address { base: RCX, index: None, offset: 0 };
        }
        // 1. Compute 64-bit guest EA into RCX without modifying flags or ea_base.
        if offset == 0 {
            self.mov(true, RCX, ea_base);
        } else {
            self.lea(true, RCX, Address { base: ea_base, index: None, offset });
        }
        // 2. Page index = EA >> 12; verify EA < 2^ADDRESS_BITS (catches TBI tags & out-of-range).
        self.mov(true, RDX, RCX);
        self.shift(true, 5, RDX, 12); // SHR RDX, 12
        self.ri(true, 7, RDX, 1 << (ADDRESS_BITS - 12)); // CMP RDX, 1 << 27
        self.code.extend([0x0f, 0x83, 0, 0, 0, 0]); // JAE miss
        let from_range = self.here();
        // 3. Extract 12-bit page offset into RCX (zero-extended to 64 bits) and reject accesses
        //    crossing a 4 KiB page boundary (`offset > 4096 - span`).
        self.ri(false, 4, RCX, 0xfff); // AND ECX, 0xfff
        let from_cross = if span > 1 {
            self.ri(false, 7, RCX, (4096 - span) as i32); // CMP ECX, 4096 - span
            self.code.extend([0x0f, 0x87, 0, 0, 0, 0]); // JA miss
            Some(self.here())
        } else {
            None
        };
        // 4. Load entry = fast_table[page_index].
        self.rm(0, true, 0x8b, RAX, Self::table(WORD_FAST_TABLE), false);
        self.rm(0, true, 0x8b, RAX, Address { base: RAX, index: Some((RDX, 3)), offset: 0 }, false);
        // 5. Verify exact 4 KiB fast permission bit (bit 63 = read, bit 62 = write).
        let from_perm = if is_write {
            self.opcode(0, true, 0x0fba, 0, 0, RAX, false); // BT RAX, 62
            self.byte(0xe0 | RAX);
            self.byte(nx2_mem::TABLE_FAST_WRITE_BIT as u8);
            self.code.extend([0x0f, 0x83, 0, 0, 0, 0]); // JNC miss
            self.here()
        } else {
            self.rr(true, 0x85, RAX, RAX); // TEST RAX, RAX (SF = bit 63)
            self.code.extend([0x0f, 0x89, 0, 0, 0, 0]); // JNS miss
            self.here()
        };
        // 6. Merge paddr[39:12] from RAX with ea[11:0] already in RCX -> 40-bit guest physical offset.
        self.rm(0, true, 0x23, RAX, Self::table(WORD_PADDR_MASK), false); // AND RAX, PADDR_MASK
        if atomic_from.is_none()
            && self.save_tlb.get(self.now).copied().unwrap_or(false)
            && let Some(guest) = base_guest
            && let Some(slot_idx) = self
                .cached_tlb
                .iter()
                .position(|c| c.is_some_and(|c| c.guest == guest && c.loop_limit.is_none()))
                .or_else(|| self.cached_tlb.iter().position(Option::is_none))
                .or_else(|| {
                    (0..TLB_SLOTS).find_map(|k| {
                        let idx = (usize::from(self.tlb_next) + k) % TLB_SLOTS;
                        if self.cached_tlb[idx].is_none_or(|c| c.loop_limit.is_none()) {
                            self.tlb_next = ((idx + 1) % TLB_SLOTS) as u8;
                            Some(idx)
                        } else {
                            None
                        }
                    })
                })
        {
            self.shift(true, 4, RDX, 12); // SHL RDX, 12 -> vbase = ea & !0xfff
            self.rm(0, true, 0x89, RDX, Self::table(WORD_TLB_BASE + TLB_STRIDE * slot_idx), false);
            self.lea(true, RDX, Address { base: RSI, index: Some((RAX, 0)), offset: 0 });
            self.rm(
                0,
                true,
                0x89,
                RDX,
                Self::table(WORD_TLB_BASE + TLB_STRIDE * slot_idx + 1),
                false,
            );
            self.cached_tlb[slot_idx] =
                Some(CachedTlb { guest, writable: is_write, loop_limit: None });
        }
        self.rr(true, 0x0b, RCX, RAX); // OR RCX, RAX
        let rejoin = self.here();
        if let Some(atomic_from) = atomic_from {
            atomic_from.push(from_range);
            if let Some(fc) = from_cross {
                atomic_from.push(fc);
            }
            atomic_from.push(from_perm);
        } else {
            self.soft_misses.push(SoftMiss {
                from_range,
                from_cross,
                from_perm,
                rejoin,
                is_write,
                held,
                flags,
                pc: self.pc,
                left: self.length - self.now,
            });
        }
        Address { base: RSI, index: Some((RCX, 0)), offset: 0 }
    }

    #[inline]
    pub(super) fn is_coalesced_follower(&self) -> bool {
        matches!(self.coalesce.get(self.now), Some(CoalesceRole::Follower { .. }))
    }

    #[inline]
    pub(super) fn coalesced_follower(&mut self) -> Option<Address> {
        if let Some(&CoalesceRole::Follower { self_delta, reload_rcx }) =
            self.coalesce.get(self.now)
        {
            if reload_rcx {
                self.rm(0, true, 0x8b, RCX, Self::table(WORD_SCRATCH), false);
            }
            return Some(Address { base: RCX, index: None, offset: self_delta });
        }
        None
    }

    fn resolve_guest(&mut self, ea_base: Reg, offset: i32, span: u32, is_write: bool) -> Address {
        if let Some(addr) = self.coalesced_follower() {
            return addr;
        }
        if let Some(&CoalesceRole::Leader {
            min_off,
            group_span,
            group_write,
            self_delta,
            spill_rcx,
        }) = self.coalesce.get(self.now)
        {
            let resolved = self.resolve_guest_into(ea_base, min_off, group_span, group_write, None);
            if resolved.base == RSI {
                // `fast_table` path returned `[RSI + RCX]`; convert `RCX` to direct host pointer.
                self.rr(true, 0x03, RCX, RSI);
            }
            if spill_rcx {
                self.rm(0, true, 0x89, RCX, Self::table(WORD_SCRATCH), false);
            }
            return Address { base: RCX, index: None, offset: self_delta };
        }
        self.resolve_guest_into(ea_base, offset, span, is_write, None)
    }

    /// Changes a base by an instruction's own offset. The space around the view is enough for a whole block of these.
    fn move_base(&mut self, n: u32, base: Reg, change: i32) {
        let guest = if n == 31 { REG_SP as u32 } else { n };
        let prev_unsafe = (self.used.unsafe_base_writes >> guest) & 1;
        let saved_tlb: [Option<CachedTlb>; TLB_SLOTS] =
            self.cached_tlb.map(|c| c.filter(|c| c.guest == guest));
        let to = self.result_or_sp(n);
        self.add_number(true, to, base, change);
        self.checked |= 1 << n;
        if prev_unsafe == 0 {
            self.used.unsafe_base_writes &= !(1 << guest);
        }
        for (i, entry) in saved_tlb.into_iter().enumerate() {
            if let Some(entry) = entry {
                self.cached_tlb[i] = Some(entry);
            }
        }
    }

    /// Xn, or a zero in `scratch`.
    fn x(&mut self, n: u32, scratch: Reg) -> Reg {
        if n == 31 {
            self.number(scratch, 0);
            scratch
        } else {
            self.hold(n, true, false)
        }
    }

    fn x_or_sp(&mut self, n: u32) -> Reg {
        self.hold(if n == 31 { REG_SP as u32 } else { n }, true, false)
    }

    /// Where a result goes: RAX for XZR, whose value nobody wants.
    fn result(&mut self, d: u32) -> Reg {
        if d == 31 { RAX } else { self.hold(d, false, true) }
    }

    fn result_or_sp(&mut self, d: u32) -> Reg {
        self.hold(if d == 31 { REG_SP as u32 } else { d }, false, true)
    }

    /// Before an instruction that changes the host's flags, and before anything is in RAX or RCX.
    fn clobber(&mut self) {
        if self.wanted.0 {
            self.save_flags();
        }
    }

    /// Changes RAX, and the host's carry.
    fn save_flags(&mut self) {
        let Flags::Host { inverted } = self.flags else { return };
        if inverted {
            self.byte(0xf5); // CMC
        }
        self.code.extend([0x9f, 0x0f, 0x90, 0xc0]); // LAHF and SETO AL
        self.store_flags(RAX);
        self.flags = Flags::Memory;
    }

    /// What `from` has, in the form of [`WORD_FLAGS`], are the guest's flags.
    fn store_flags(&mut self, from: Reg) {
        self.rm(0, false, 0x89, from, Self::table(WORD_FLAGS), false);
    }

    /// N, Z, C and V from bit 3 to 0, in the form of [`WORD_FLAGS`].
    const fn flag_bits(nzcv: u32) -> u64 {
        ((nzcv >> 3 & 1) << 15 | (nzcv >> 2 & 1) << 14 | (nzcv >> 1 & 1) << 8 | nzcv & 1) as u64
    }

    /// The flags of the last instruction are the guest's from now on.
    fn set_flags(&mut self, inverted: bool) {
        self.flags = if self.wanted.1 { Flags::Host { inverted } } else { Flags::Memory };
    }

    /// Makes a condition of the host out of one of the guest. It can change RAX.
    fn condition(&mut self, code: u32) -> u8 {
        if code >= 14 {
            return CC_ALWAYS;
        }
        let mut inverted = match self.flags {
            Flags::Host { inverted } => inverted,
            Flags::Memory => {
                self.rm(0, false, 0x8b, RAX, Self::table(WORD_FLAGS), false);
                self.code.extend([0x04, 0x7f, 0x9e]); // ADD AL, 127 for V, and SAHF for the others
                false
            }
        };
        if code >> 1 == 4 && !inverted {
            self.byte(0xf5); // CMC
            inverted = true;
            if self.flags != Flags::Memory {
                self.flags = Flags::Host { inverted };
            }
        }
        let direct = match code >> 1 {
            0 => 0x4,
            1 if inverted => 0x3,
            1 => 0x2,
            2 => 0x8,
            3 => 0x0,
            4 => 0x7,
            5 => 0xd,
            _ => 0xf,
        };
        direct ^ code as u8 & 1
    }

    /// Adds to `to` without a change of the flags.
    fn add_number(&mut self, wide: bool, to: Reg, from: Reg, offset: i32) {
        if offset == 0 {
            self.mov(wide, to, from);
        } else {
            self.lea(wide, to, Address { base: from, index: None, offset });
        }
    }

    /// The second operand with its shift: in its own register or in `scratch`.
    fn shifted(&mut self, wide: bool, m: u32, kind: u32, by: u32, scratch: Reg) -> Reg {
        let reg = self.x(m, scratch);
        if by == 0 || m == 31 {
            return reg;
        }
        if kind == 3 {
            self.rotate(wide, scratch, reg, by);
        } else {
            self.clobber();
            self.mov(wide, scratch, reg);
            self.shift(wide, [4, 5, 7][kind as usize], scratch, by);
        }
        scratch
    }

    fn extended(&mut self, m: u32, option: u32, by: u32, scratch: Reg) -> Reg {
        if by != 0 {
            self.clobber();
        }
        let reg = self.x(m, scratch);
        match option {
            0 => self.opcode_byte(false, 0x0fb6, scratch, reg),
            1 => self.rr(false, 0x0fb7, scratch, reg),
            2 => self.mov(false, scratch, reg),
            4 => self.opcode_byte(true, 0x0fbe, scratch, reg),
            5 => self.rr(true, 0x0fbf, scratch, reg),
            6 => self.rr(true, 0x63, scratch, reg),
            _ if by == 0 => return reg,
            _ => self.mov(true, scratch, reg),
        }
        if by != 0 {
            self.shift(true, 4, scratch, by);
        }
        scratch
    }

    /// An instruction whose second register is one byte.
    fn opcode_byte(&mut self, wide: bool, opcode: u32, reg: Reg, rm: Reg) {
        self.opcode(0, wide, opcode, reg, 0, rm, rm >= 4);
        self.byte(0xc0 | (reg & 7) << 3 | rm & 7);
    }

    /// The access of a load or store of one X or W register.
    fn transfer(&mut self, word: u32, address: Address) {
        let (register, size) = (bits(word, 0, 5), bits(word, 30, 2));
        let kind = bits(word, 22, 2);
        if kind == 0 {
            self.store(size, register, address);
            return;
        }
        self.place();
        let to = self.result(register);
        let (wide, opcode) = match (size, kind) {
            (0, 1) => (false, 0x0fb6),
            (1, 1) => (false, 0x0fb7),
            (2, 1) => (false, 0x8b),
            (3, _) => (true, 0x8b),
            (0, _) => (kind == 2, 0x0fbe),
            (1, _) => (kind == 2, 0x0fbf),
            _ => (true, 0x63),
        };
        self.rm(0, wide, opcode, to, address, false);
    }

    fn store(&mut self, size: u32, register: u32, address: Address) {
        if register == 31 {
            self.place();
            let (prefix, opcode) =
                (if size == 1 { 0x66 } else { 0 }, if size == 0 { 0xc6 } else { 0xc7 });
            self.rm(prefix, size == 3, opcode, 0, address, false);
            self.code.extend(&[0; 4][..[1, 2, 4, 4][size as usize]]);
            return;
        }
        let from = self.hold(register, true, false);
        self.place();
        match size {
            0 => self.rm(0, false, 0x88, from, address, from >= 4),
            1 => self.rm(0x66, false, 0x89, from, address, false),
            _ => self.rm(0, size == 3, 0x89, from, address, false),
        }
    }

    /// Does one instruction, and says whether it was the end of the block.
    fn instruction(&mut self, op: Op, word: u32) -> bool {
        let wide = bit(word, 31);
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let pc = self.pc;
        let next = pc.wrapping_add(4);
        match op {
            Op::Hint => {
                // Emit x86 `PAUSE` for `YIELD` (`0xd503_203f`) and `WFE` (`0xd503_205f`) so guest
                // spin-wait loops yield front-end execution resources and cut power/heat.
                if matches!(word, 0xd503_203f | 0xd503_205f) {
                    self.code.extend([0xf3, 0x90]);
                }
            }
            Op::Prfm => {}
            Op::Clrex => {
                self.rm(
                    0,
                    false,
                    0xc6,
                    0,
                    Self::context(
                        offset_of!(ThreadContext, exclusive) + offset_of!(Exclusive, size),
                    ),
                    false,
                );
                self.byte(0);
            }
            Op::AdcSbc => {
                let (subtract, flags) = (bit(word, 30), bit(word, 29));
                if !flags && self.wanted.1 {
                    self.save_flags();
                }
                let a = self.x(n, RDX);
                let b = self.x(m, RCX);
                self.mov(true, RDX, a);
                match self.flags {
                    Flags::Host { inverted } => {
                        if inverted != subtract {
                            self.byte(0xf5); // CMC
                        }
                    }
                    Flags::Memory => {
                        self.rm(0, false, 0x8b, RAX, Self::table(WORD_FLAGS), false);
                        self.byte(0x9e); // SAHF (loads CF = guest C)
                        if subtract {
                            self.byte(0xf5); // CMC (CF = !C for SBB)
                        }
                    }
                }
                self.rr(wide, if subtract { 0x1b } else { 0x13 }, RDX, b); // SBB / ADC
                if flags {
                    self.set_flags(subtract);
                } else {
                    self.flags = Flags::Memory;
                }
                let to = self.result(d);
                self.mov(wide, to, RDX);
            }
            Op::LdrLit => {
                let target = pc.wrapping_add_signed(sign_extend(bits(word, 5, 19), 19) << 2);
                let kind = bits(word, 30, 2);
                let span = if kind == 1 { 8 } else { 4 };
                self.number(RDX, target);
                let mem = self.resolve_guest(RDX, 0, span, false);
                let to = self.result(d);
                let (wide_load, opcode) = match kind {
                    0 => (false, 0x8b),
                    1 => (true, 0x8b),
                    _ => (true, 0x63),
                };
                self.rm(0, wide_load, opcode, to, mem, false);
            }
            Op::LdrLitSimd => {
                let target = pc.wrapping_add_signed(sign_extend(bits(word, 5, 19), 19) << 2);
                let size = 4 << bits(word, 30, 2);
                self.number(RDX, target);
                let mem = self.resolve_guest(RDX, 0, size, false);
                self.transfer_vector(d, size, true, mem);
            }
            // It only has to be there.
            Op::DcClean => {
                let address = self.x(d, RDX);
                let mem = self.resolve_guest(address, 0, 1, false);
                self.rm(0, false, 0x0fb6, RAX, mem, false);
            }
            Op::Barrier => {
                self.clear_tlb();
                self.code.extend([0x0f, 0xae, 0xf0]); // MFENCE
            }
            Op::Rev => {
                let from = self.x(n, RAX);
                let to = self.result(d);
                self.mov(wide, to, from);
                self.opcode(0, wide, 0x0fc8 | u32::from(to & 7), 0, 0, to, false); // BSWAP
                match bits(word, 10, 2) {
                    1 => self.rotate(false, to, to, 16),
                    2 if wide => self.rotate(true, to, to, 32),
                    _ => {}
                }
            }
            Op::Adr => {
                let offset = sign_extend(bits(word, 5, 19) << 2 | bits(word, 29, 2), 21);
                let address = if wide {
                    (pc & !0xfff).wrapping_add_signed(offset << 12)
                } else {
                    pc.wrapping_add_signed(offset)
                };
                let to = self.result(d);
                self.number(to, address);
                self.known[d as usize] = (d != 31).then_some(address);
            }
            Op::AddSubImm | Op::AddSubShift | Op::AddSubExt => self.add_or_subtract(op, word),
            Op::LogicImm | Op::LogicShift => self.logic(op, word),
            Op::MovWide => {
                let by = 16 * bits(word, 21, 2);
                let value = u64::from(bits(word, 5, 16)) << by;
                let mask = if wide { u64::MAX } else { 0xffff_ffff };
                let kind = bits(word, 29, 2);
                let known = self.known.get(d as usize).copied().flatten().filter(|_| d != 31);
                let made = match kind {
                    0 => Some(!value & mask),
                    2 => Some(value),
                    _ => known.map(|known| (known & !(0xffff << by) | value) & mask),
                };
                if let Some(made) = made.filter(|_| d != 31) {
                    // Another MOVK for the same register makes the number itself. Its word differs in the number and the place.
                    let more = |next: u32| next & 0xff80_001f == word & 0x8000_001f | 0x7280_0000;
                    if !self.next.is_some_and(more) {
                        let to = self.result(d);
                        self.number(to, made);
                    }
                    self.known[d as usize] = Some(made);
                    return false;
                }
                match kind {
                    3 if d != 31 => {
                        self.clobber();
                        let to = self.hold(d, true, true);
                        self.number(RAX, mask & !(0xffff << by));
                        self.rr(true, 0x23, to, RAX);
                        self.number(RAX, value);
                        self.rr(true, 0x0b, to, RAX);
                    }
                    kind => {
                        let to = self.result(d);
                        self.number(to, if kind == 0 { !value & mask } else { value });
                    }
                }
            }
            Op::Bitfield => self.bitfield(word),
            Op::Extr => {
                let by = bits(word, 10, 6);
                if n == m && n != 31 {
                    let from = self.x(n, RAX);
                    let to = self.result(d);
                    self.rotate(wide, to, from, by);
                } else {
                    self.clobber();
                    let (high, low) = (self.x(n, RCX), self.x(m, RAX));
                    self.mov(wide, RAX, low);
                    if by != 0 {
                        self.rr(wide, 0x0fac, high, RAX); // SHRD
                        self.byte(by as u8);
                    }
                    let to = self.result(d);
                    self.mov(true, to, RAX);
                }
            }
            Op::CondCmp => {
                // All that needs a register comes before the jump.
                let a = self.x(n, RDX);
                let b = if bit(word, 11) || m == 31 { None } else { Some(self.x(m, RDX)) };
                let number = if bit(word, 11) { m } else { 0 };
                let holds = self.condition(bits(word, 12, 4));
                let mut other = None;
                if holds != CC_ALWAYS {
                    self.code.extend([0x70 | holds ^ 1, 0]);
                    other = Some(self.code.len());
                }
                let subtract = bit(word, 30);
                match (b, subtract) {
                    (Some(b), true) => self.rr(wide, 0x3b, a, b),
                    (None, true) => self.ri(wide, 7, a, number as i32),
                    (b, false) => {
                        self.mov(true, RAX, a);
                        match b {
                            Some(b) => self.rr(wide, 0x03, RAX, b),
                            None => self.ri(wide, 0, RAX, number as i32),
                        }
                    }
                }
                self.flags = Flags::Host { inverted: subtract };
                self.save_flags();
                if let Some(other) = other {
                    self.code.extend([0xeb, 0]);
                    let end = self.code.len();
                    self.code[other - 1] = (end - other) as u8;
                    self.number(RAX, Self::flag_bits(bits(word, 0, 4)));
                    self.store_flags(RAX);
                    self.code[end - 1] = (self.code.len() - end) as u8;
                }
            }
            Op::CondSel => {
                let holds = self.condition(bits(word, 12, 4));
                let invert = bit(word, 30);
                let inc = bit(word, 10);
                // `CSET Xd, !cond` (`CSINC Xd, XZR, XZR, cond`): 2 instructions (`SETcc AL; MOVZX`).
                if n == 31 && m == 31 && !invert && inc {
                    if d != 31 {
                        let to = self.result(d);
                        if holds == CC_ALWAYS {
                            self.number(to, 0);
                        } else {
                            self.code.extend([0x0f, 0x90 | (holds ^ 1), 0xc0]); // SETcc AL
                            self.opcode_byte(false, 0x0fb6, to, RAX); // MOVZX to, AL
                        }
                    }
                    return false;
                }
                // Plain `CSEL Xd, Xn, Xm, cond`: emit directly into `to` when `d != n`.
                if !invert && !inc && d != 31 && holds != CC_ALWAYS && d != n {
                    let a = self.x(n, RCX);
                    let b = self.x(m, RDX);
                    let to = self.result(d);
                    self.mov(wide, to, b);
                    self.rr(wide, 0x0f40 | u32::from(holds), to, a);
                    return false;
                }
                let b = self.x(m, RDX);
                self.mov(true, RDX, b);
                if invert {
                    self.rr(true, 0xf7, 2, RDX); // NOT leaves the flags alone.
                }
                if inc {
                    self.add_number(true, RDX, RDX, 1);
                }
                let a = self.x(n, RCX);
                if holds == CC_ALWAYS {
                    self.mov(true, RDX, a);
                } else {
                    self.rr(true, 0x0f40 | u32::from(holds), RDX, a);
                }
                let to = self.result(d);
                self.mov(wide, to, RDX);
            }
            Op::Div => {
                self.clobber();
                let (a, b) = (self.x(n, RAX), self.x(m, RCX));
                self.mov(wide, RCX, b);
                self.mov(wide, RAX, a);
                let signed = bit(word, 10);
                let mut body = Vec::new();
                std::mem::swap(&mut body, &mut self.code);
                if signed {
                    // The host traps for the lowest number by -1.
                    self.ri(wide, 7, RCX, -1);
                    let skip = if wide { 5 } else { 4 };
                    self.code.extend([0x75, skip]);
                    self.rr(wide, 0xf7, 3, RAX); // NEG
                    let division = if wide { 5 } else { 3 };
                    self.code.extend([0xeb, division]);
                    if wide {
                        self.byte(0x48);
                    }
                    self.byte(0x99); // CDQ or CQO
                    self.rr(wide, 0xf7, 7, RCX);
                } else {
                    self.rr(false, 0x33, RDX, RDX);
                    self.rr(wide, 0xf7, 6, RCX);
                }
                std::mem::swap(&mut body, &mut self.code);
                self.rr(wide, 0x85, RCX, RCX);
                self.code.extend([0x75, 4]);
                self.rr(false, 0x33, RAX, RAX);
                self.code.extend([0xeb, body.len() as u8]);
                self.code.extend(body);
                let to = self.result(d);
                self.mov(wide, to, RAX);
            }
            Op::ShiftReg => {
                let kind = bits(word, 10, 2);
                if kind == 3 {
                    self.clobber();
                }
                let (from, by) = (self.x(n, RAX), self.x(m, RCX));
                if kind == 3 {
                    self.mov(true, RCX, by);
                    self.mov(true, RAX, from);
                    self.opcode(0, wide, 0xd3, 0, 0, RAX, false);
                    self.byte(0xc8 | RAX);
                    let to = self.result(d);
                    self.mov(wide, to, RAX);
                } else {
                    let to = self.result(d);
                    self.shift_by(wide, [1, 3, 2][kind as usize], to, from, by);
                }
            }
            Op::Clz => {
                self.clobber();
                let from = self.x(n, RAX);
                let to = self.result(d);
                self.opcode(0xf3, wide, 0x0fbd, to, 0, from, false);
                self.byte(0xc0 | (to & 7) << 3 | from & 7);
            }
            Op::Rbit => {
                self.clobber();
                let from = self.x(n, RAX);
                self.mov(wide, RAX, from);
                self.opcode(0, wide, 0x0fc8, 0, 0, RAX, false); // BSWAP
                for (by, mask) in [
                    (4, 0x0f0f_0f0f_0f0f_0f0f_u64),
                    (2, 0x3333_3333_3333_3333),
                    (1, 0x5555_5555_5555_5555),
                ] {
                    self.number(RCX, if wide { mask } else { mask & 0xffff_ffff });
                    self.mov(wide, RDX, RAX);
                    self.shift(wide, 5, RDX, by);
                    self.rr(wide, 0x23, RDX, RCX);
                    self.rr(wide, 0x23, RAX, RCX);
                    self.shift(wide, 4, RAX, by);
                    self.rr(wide, 0x0b, RAX, RDX);
                }
                let to = self.result(d);
                self.mov(true, to, RAX);
            }
            Op::Crc32 => self.checksum(word),
            _ if ATOMIC.contains(&op) => {
                self.clear_tlb();
                self.atomic(op, word);
                self.clear_tlb();
            }
            Op::Madd | Op::MaddLong => {
                self.clobber();
                let long = op == Op::MaddLong;
                let (a, b) = (self.x(n, RAX), self.x(m, RCX));
                if long && !bit(word, 23) {
                    self.rr(true, 0x63, RAX, a);
                    self.rr(true, 0x63, RCX, b);
                    self.rr(true, 0x0faf, RAX, RCX);
                } else if long {
                    self.mov(false, RAX, a);
                    self.mov(false, RCX, b);
                    self.rr(true, 0x0faf, RAX, RCX);
                } else {
                    self.mov(true, RAX, a);
                    self.rr(wide, 0x0faf, RAX, b);
                }
                let c = bits(word, 10, 5);
                let subtract = bit(word, 15);
                let wide = wide || long;
                if c == 31 {
                    if subtract {
                        self.rr(wide, 0xf7, 3, RAX); // NEG
                    }
                    let to = self.result(d);
                    self.mov(wide, to, RAX);
                } else {
                    let c = self.x(c, RCX);
                    if subtract {
                        self.mov(true, RCX, c);
                        self.rr(wide, 0x2b, RCX, RAX);
                        let to = self.result(d);
                        self.mov(wide, to, RCX);
                    } else {
                        let to = self.result(d);
                        self.lea(wide, to, Address { base: c, index: Some((RAX, 0)), offset: 0 });
                    }
                }
            }
            Op::MulHigh => {
                self.clobber();
                let (a, b) = (self.x(n, RAX), self.x(m, RCX));
                self.mov(true, RAX, a);
                self.rr(true, 0xf7, if bit(word, 23) { 4 } else { 5 }, b);
                let to = self.result(d);
                self.mov(true, to, RDX);
            }
            Op::LdStUnsigned => {
                if let Some(val) = self.const_u64 {
                    let to = self.result(d);
                    self.number(to, val);
                    self.known[d as usize] = (d != 31).then_some(val);
                    return false;
                }
                let scale = bits(word, 30, 2);
                let offset = (bits(word, 10, 12) << scale) as i32;
                let mem = match self.coalesced_follower() {
                    Some(mem) => mem,
                    None => {
                        let base = self.base(n);
                        self.resolve_guest(base, offset, 1 << scale, bits(word, 22, 2) == 0)
                    }
                };
                self.transfer(word, mem);
            }
            Op::LdStUnscaled | Op::LdStIndexed => {
                let scale = bits(word, 30, 2);
                let change = sign_extend(bits(word, 12, 9), 9) as i32;
                let indexed = op == Op::LdStIndexed;
                let base = (indexed || !self.is_coalesced_follower()).then(|| self.base(n));
                let before = !indexed || bit(word, 11);
                let mem = match self.coalesced_follower() {
                    Some(mem) => mem,
                    None => self.resolve_guest(
                        base.expect("non-follower has base"),
                        if before { change } else { 0 },
                        1 << scale,
                        bits(word, 22, 2) == 0,
                    ),
                };
                self.transfer(word, mem);
                if indexed {
                    self.move_base(n, base.expect("indexed op has base"), change);
                }
            }
            Op::LdStReg => {
                let scale = bits(word, 30, 2);
                let by = if bit(word, 12) { scale } else { 0 };
                let base = self.x_or_sp(n);
                let index = self.extended(m, bits(word, 13, 3), 0, RCX);
                self.lea(true, RDX, Address { base, index: Some((index, by as u8)), offset: 0 });
                let mem = self.resolve_guest(RDX, 0, 1 << scale, bits(word, 22, 2) == 0);
                self.transfer(word, mem);
            }
            Op::Pair => {
                let kind = bits(word, 30, 2);
                let size = if kind == 2 { 3 } else { 2 };
                let second = bits(word, 10, 5);
                let (load, mode) = (bit(word, 22), bits(word, 23, 2));
                let change = (sign_extend(bits(word, 15, 7), 7) << size) as i32;
                let base = (mode & 1 == 1 || !self.is_coalesced_follower()).then(|| self.base(n));
                let offset = if mode == 1 { 0 } else { change };
                let low = match self.coalesced_follower() {
                    Some(mem) => mem,
                    None => self.resolve_guest(
                        base.expect("non-follower has base"),
                        offset,
                        2 << size,
                        !load,
                    ),
                };
                let high = Address { offset: low.offset + (1 << size), ..low };
                if load {
                    let (wide, opcode) = [(false, 0x8b), (true, 0x63), (true, 0x8b)][kind as usize];
                    // `resolve_guest` already validated the full `2 << size` span before either
                    // load, and `can()` guarantees `d != second`, so we can load directly into the
                    // destination registers without bouncing through `RDX`.
                    self.place();
                    let to1 = self.result(d);
                    self.rm(0, wide, opcode, to1, low, false);
                    let to2 = self.result(second);
                    self.rm(0, wide, opcode, to2, high, false);
                } else {
                    self.store(size, d, low);
                    self.store(size, second, high);
                }
                if mode & 1 == 1 {
                    self.move_base(n, base.expect("pair writeback has base"), change);
                }
            }
            Op::Ldar => {
                // The host never does a load before an earlier one, nor a store.
                // ARMv8.4-A FEAT_LSE2: LDAR/LDAPR do not alignment-fault.
                self.clear_tlb();
                let scale = bits(word, 30, 2);
                let base = self.base(n);
                let mem = self.resolve_guest(base, 0, 1 << scale, false);
                self.transfer(word & !(3 << 22) | 1 << 22, mem);
                self.clear_tlb();
            }
            Op::Stlr => {
                // ARMv8.4-A FEAT_LSE2: STLR does not alignment-fault.
                self.clear_tlb();
                let scale = bits(word, 30, 2);
                let base = self.base(n);
                let mem = self.resolve_guest(base, 0, 1 << scale, true);
                self.store(scale, d, mem);
                self.clobber();
                // Full StoreLoad barrier without MFENCE serializing penalty on x86-64.
                self.code.extend([0xf0, 0x83, 0x04, 0x24, 0x00]); // LOCK ADD DWORD PTR [RSP], 0
                self.clear_tlb();
            }
            Op::Mrs => {
                let register = system_register(word).expect("it is supported");
                match register {
                    SystemRegister::TpidrEl0 | SystemRegister::TpidrroEl0 => {
                        let to = self.result(d);
                        let slot = if register == SystemRegister::TpidrEl0 {
                            REG_TPIDR
                        } else {
                            REG_TPIDR + 1
                        };
                        self.rm(0, true, 0x8b, to, Self::slot(slot), false);
                    }
                    SystemRegister::CtrEl0 => {
                        let to = self.result(d);
                        self.number(to, CTR_EL0_VALUE);
                    }
                    SystemRegister::DczidEl0 => {
                        let to = self.result(d);
                        self.number(to, DCZID_EL0_VALUE);
                    }
                    SystemRegister::CntfrqEl0 => {
                        let to = self.result(d);
                        self.number(to, nx2_types::COUNTER_HZ);
                    }
                    SystemRegister::Cntpct => {
                        self.clobber();
                        let to = self.result(d);
                        self.byte(0xe8); // CALL rel32
                        self.distance(self.around.ticks);
                        if d != 31 {
                            self.mov(true, to, RAX);
                        }
                    }
                }
            }
            Op::BranchReg => {
                let kind = bits(word, 21, 2);
                let target = self.x(if kind == 2 && bit(word, 11) { 30 } else { n }, RDX);
                self.mov(true, RDX, target);
                let call = (kind == 1).then(|| self.result(30));
                if let Some(link) = call {
                    self.number(link, next);
                }
                self.flush();
                match kind {
                    2 => self.go_back(),
                    _ => self.look_up(call.map(|link| (link, next))),
                }
                return true;
            }
            Op::Svc | Op::Brk => {
                self.flush();
                let (after, kind) = if op == Op::Svc { (next, EXIT_SVC) } else { (pc, EXIT_BRK) };
                self.leave(after, kind | u64::from(bits(word, 5, 16)) << 8);
                return true;
            }
            _ => self.vector_instruction(op, word),
        }
        false
    }

    /// CRC32 and CRC32C, of which the host has only the second.
    fn checksum(&mut self, word: u32) {
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let width = 8 << bits(word, 10, 2);
        let wide = width == 64;
        if bit(word, 12) {
            let (from, data) = (self.x(n, RAX), self.x(m, RCX));
            self.mov(false, RAX, from);
            if width == 16 {
                self.byte(0x66);
            }
            self.byte(0xf2);
            self.byte(0x40 | u8::from(wide) << 3 | data >> 3);
            self.code.extend([0x0f, 0x38, if width == 8 { 0xf0 } else { 0xf1 }, 0xc0 | data & 7]);
        } else {
            self.clobber();
            let (from, data) = (self.x(n, RDX), self.x(m, RCX));
            // The polynomial goes into (sum ^ data) a number of times. That number is found by a multiplication with its
            // inverse, and what remains is above the bits that it takes away.
            self.mov(false, RAX, from);
            self.rr(true, 0x33, RAX, data);
            self.shift(true, 4, RAX, 64 - width);
            self.xmm_from(0, RAX);
            for factor in [CHECKSUM_INVERSE, CHECKSUM] {
                self.number(RCX, factor);
                self.xmm_from(1, RCX);
                self.code.extend([0x66, 0x0f, 0x3a, 0x44, 0xc1, 0]); // PCLMULQDQ XMM0, XMM1
            }
            self.code.extend([0x66, 0x0f, 0x3a, 0x16, 0xc0, 2]); // PEXTRD EAX, XMM0, 2
            if width < 32 {
                self.mov(false, RCX, from);
                self.shift(false, 5, RCX, width);
                self.rr(false, 0x33, RAX, RCX);
            }
        }
        let to = self.result(d);
        self.mov(false, to, RAX);
    }

    fn xmm_from(&mut self, to: Reg, from: Reg) {
        self.opcode(0x66, true, 0x0f6e, to, 0, from, false);
        self.byte(0xc0 | (to & 7) << 3 | from & 7);
    }

    fn add_or_subtract(&mut self, op: Op, word: u32) {
        let (wide, subtract, flags) = (bit(word, 31), bit(word, 30), bit(word, 29));
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let flags_wanted = flags && self.wanted.1;
        let kind = if subtract { 0x2b } else { 0x03 };
        if op == Op::AddSubImm {
            let number = (bits(word, 10, 12) << (12 * bits(word, 22, 1))) as i32;
            let a = self.x_or_sp(n);
            if !flags_wanted {
                let keep_guest = (wide && d == n && (d != 31 || !flags) && number < 4096)
                    .then_some(if n == 31 { REG_SP as u32 } else { n });
                let prev_unsafe = keep_guest.map(|g| (self.used.unsafe_base_writes >> g) & 1);
                let saved_tlb: [Option<CachedTlb>; TLB_SLOTS] = match keep_guest {
                    Some(g) => self.cached_tlb.map(|c| c.filter(|c| c.guest == g)),
                    None => [None; TLB_SLOTS],
                };
                let to = if flags { self.result(d) } else { self.result_or_sp(d) };
                self.add_number(wide, to, a, if subtract { -number } else { number });
                if let (Some(g), Some(0)) = (keep_guest, prev_unsafe) {
                    self.used.unsafe_base_writes &= !(1 << g);
                }
                for (i, entry) in saved_tlb.into_iter().enumerate() {
                    if let Some(entry) = entry {
                        self.cached_tlb[i] = Some(entry);
                    }
                }
            } else if subtract && d == 31 {
                self.ri(wide, 7, a, number);
            } else {
                let keep_guest = (wide && d == n && d != 31 && number < 4096).then_some(n);
                let prev_unsafe = keep_guest.map(|g| (self.used.unsafe_base_writes >> g) & 1);
                let saved_tlb: [Option<CachedTlb>; TLB_SLOTS] = match keep_guest {
                    Some(g) => self.cached_tlb.map(|c| c.filter(|c| c.guest == g)),
                    None => [None; TLB_SLOTS],
                };
                let to = self.result(d);
                self.mov(true, to, a);
                self.ri(wide, if subtract { 5 } else { 0 }, to, number);
                if let (Some(g), Some(0)) = (keep_guest, prev_unsafe) {
                    self.used.unsafe_base_writes &= !(1 << g);
                }
                for (i, entry) in saved_tlb.into_iter().enumerate() {
                    if let Some(entry) = entry {
                        self.cached_tlb[i] = Some(entry);
                    }
                }
            }
        } else {
            if subtract {
                self.clobber();
            }
            let (a, b) = if op == Op::AddSubShift {
                let (kind, by) = (bits(word, 22, 2), bits(word, 10, 6));
                if !flags_wanted && !subtract && kind == 0 && by <= 3 && n != 31 && m != 31 {
                    // One LEA does it all.
                    let (a, b) = (self.x(n, RAX), self.x(m, RCX));
                    let to = self.result(d);
                    self.lea(wide, to, Address { base: a, index: Some((b, by as u8)), offset: 0 });
                    return;
                }
                let b = self.shifted(wide, m, kind, by, RCX);
                (self.x(n, RAX), b)
            } else {
                let b = self.extended(m, bits(word, 13, 3), bits(word, 10, 3), RCX);
                (self.x_or_sp(n), b)
            };
            if flags_wanted && subtract && d == 31 {
                self.rr(wide, 0x3b, a, b);
            } else if !flags_wanted && !subtract {
                let to = if flags || op == Op::AddSubShift {
                    self.result(d)
                } else {
                    self.result_or_sp(d)
                };
                self.lea(wide, to, Address { base: a, index: Some((b, 0)), offset: 0 });
            } else {
                let to = if flags || op == Op::AddSubShift {
                    self.result(d)
                } else {
                    self.result_or_sp(d)
                };
                if to == b && to != a {
                    self.mov(true, RAX, a);
                    self.rr(wide, kind, RAX, b);
                    self.mov(true, to, RAX);
                } else {
                    self.mov(true, to, a);
                    self.rr(wide, kind, to, b);
                }
            }
        }
        if flags {
            self.set_flags(subtract);
        }
    }

    fn logic(&mut self, op: Op, word: u32) {
        let wide = bit(word, 31);
        let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
        let opcode = bits(word, 29, 2);
        let (rr, ri) = [(0x23, 4), (0x0b, 1), (0x33, 6), (0x23, 4)][opcode as usize];
        if op == Op::LogicShift && n == 31 && opcode == 1 && !bit(word, 21) {
            // MOV of a register.
            let b = self.shifted(wide, m, bits(word, 22, 2), bits(word, 10, 6), RCX);
            let to = self.result(d);
            self.mov(wide, to, b);
            return;
        }
        self.clobber();
        let mut number = None;
        let b = if op == Op::LogicImm {
            let mask = bit_mask(word) & if wide { u64::MAX } else { 0xffff_ffff };
            let low = if wide { i32::try_from(mask.cast_signed()).ok() } else { Some(mask as i32) };
            number = low;
            if low.is_none() {
                self.number(RCX, mask);
            }
            RCX
        } else {
            let mut b = self.shifted(wide, m, bits(word, 22, 2), bits(word, 10, 6), RCX);
            if bit(word, 21) {
                self.mov(true, RCX, b);
                self.rr(wide, 0xf7, 2, RCX); // NOT
                b = RCX;
            }
            b
        };
        let a = self.x(n, RAX);
        if opcode == 3 && d == 31 {
            // `TST` (`ANDS XZR, ...`): emit native `TEST` directly (zero `MOV` and macro-fuses
            // with a following conditional branch).
            match number {
                Some(imm) => {
                    self.opcode(0, wide, 0xf7, 0, 0, a, false);
                    self.byte(0xc0 | (a & 7));
                    self.code.extend(imm.to_le_bytes());
                }
                None => self.rr(wide, 0x85, b, a),
            }
            self.set_flags(false);
            return;
        }
        let to =
            if op == Op::LogicImm && opcode != 3 { self.result_or_sp(d) } else { self.result(d) };
        let work = if to == b && to != a { RAX } else { to };
        self.mov(true, work, a);
        match number {
            Some(number) => self.ri(wide, ri, work, number),
            None => self.rr(wide, rr, work, b),
        }
        if work != to {
            self.mov(true, to, work);
        }
        if opcode == 3 {
            self.set_flags(false);
        }
    }

    fn bitfield(&mut self, word: u32) {
        let wide = bit(word, 31);
        let size = if wide { 64 } else { 32 };
        let (d, n) = (bits(word, 0, 5), bits(word, 5, 5));
        let (r, s) = (bits(word, 16, 6), bits(word, 10, 6));
        let (length, from, to) = if s >= r { (s - r + 1, r, 0) } else { (s + 1, 0, size - r) };
        let kind = bits(word, 29, 2);
        // One move is enough, and changes no flags.
        let simple = kind != 1 && from == 0 && to == 0 && matches!(length, 8 | 16 | 32);
        if !simple {
            self.clobber();
        }
        let source = self.x(n, RAX);
        if kind == 1 {
            let ones = u64::MAX >> (64 - length);
            self.mov(wide, RAX, source);
            self.shift(wide, 5, RAX, from);
            let limit = if wide { u64::MAX } else { 0xffff_ffff };
            if d == 31 {
                return;
            }
            self.number(RCX, ones);
            self.rr(true, 0x23, RAX, RCX);
            self.shift(true, 4, RAX, to);
            let reg = self.hold(d, true, true);
            self.number(RCX, limit & !(ones << to));
            self.rr(true, 0x23, reg, RCX);
            self.rr(true, 0x0b, reg, RAX);
            return;
        }
        let signed = kind == 0;
        if simple {
            let reg = self.result(d);
            match (length, signed) {
                (8, false) => self.opcode_byte(false, 0x0fb6, reg, source),
                (8, true) => self.opcode_byte(wide, 0x0fbe, reg, source),
                (16, false) => self.rr(false, 0x0fb7, reg, source),
                (16, true) => self.rr(wide, 0x0fbf, reg, source),
                (_, true) if wide => self.rr(true, 0x63, reg, source),
                _ => self.mov(false, reg, source),
            }
            return;
        }
        let reg = self.result(d);
        self.mov(wide, reg, source);
        if !signed && to == 0 && length < 32 && from + length < size {
            self.shift(wide, 5, reg, from);
            self.ri(false, 4, reg, ((1_u32 << length) - 1) as i32);
        } else {
            // To the top, so that the bits above it go, and then down to its place.
            self.shift(wide, 4, reg, size - length - from);
            self.shift(wide, if signed { 7 } else { 5 }, reg, size - length - to);
        }
    }

    /// Writes back what has changed. The host registers keep their values, apart from RAX and RCX.
    fn flush(&mut self) {
        self.save_flags();
        self.write_all_back();
    }

    fn write_all_back(&mut self) {
        POOL.into_iter().for_each(|reg| self.write_back(reg));
        self.write_vectors_back();
    }

    fn write_vectors_back(&mut self) {
        VECTORS.into_iter().for_each(|reg| self.write_vector_back(reg));
    }

    /// The context has all that has changed. A loop still writes back at its end what it changes anywhere.
    fn written(&mut self) {
        for (reg, slot) in self.held.general.iter_mut().enumerate() {
            if let Some(held) = slot {
                held.changed &= (self.fixed_regs >> reg & 1) != 0;
            }
        }
        for (reg, slot) in self.held.vectors.iter_mut().enumerate() {
            if let Some(held) = slot {
                held.changed &= (self.fixed_vector_regs >> reg & 1) != 0;
            }
        }
    }

    /// Loads all that is held, after something else has changed the context.
    fn load_all(&mut self) {
        for reg in POOL {
            if let Some(held) = self.held.general[reg as usize] {
                self.rm(0, true, 0x8b, reg, Self::slot(held.guest as usize), false);
            }
        }
        for reg in VECTORS {
            if let Some(held) = self.held.vectors[reg as usize] {
                self.load_vector(reg, 16, Self::v(held.guest));
            }
        }
    }

    /// Leaves with a number.
    fn leave(&mut self, pc: u64, exit: u64) {
        self.number(RAX, pc);
        self.store_pc(RAX);
        self.number(RAX, exit);
        self.byte(0xe9);
        self.distance(self.around.back);
    }

    /// Goes to the block at `target`. The distance is changed while other cores run this, so it is one aligned number.
    fn go_on(&mut self, target: u64) {
        while !(self.code.len() + 1).is_multiple_of(4) {
            self.byte(0x90);
        }
        self.byte(0xe9);
        self.links.push((self.here(), target));
        self.code.extend([0; 4]);
    }

    /// The guest calls a function, with `next`, which `link` has, as the address to return to. It is a call of the host too, so
    /// that the host knows where the guest's return goes. The stack gets `next` and the host's address.
    fn call(&mut self, link: Reg, next: u64) {
        self.push(link);
        self.code.extend([0xe8, 0, 0, 0, 0]);
        let from = self.code.len();
        // The host returns to here, and the call goes behind it.
        self.go_on(next);
        let distance = (self.code.len() - from) as i32;
        self.code[from - 4..from].copy_from_slice(&distance.to_le_bytes());
    }

    fn push(&mut self, reg: Reg) {
        self.opcode(0, false, 0x50 | u32::from(reg & 7), 0, 0, reg, false);
    }

    /// Returns to the address in RDX: with the host, when that is where the last call that is still there came from.
    fn go_back(&mut self) {
        let expected = Address { base: RSP, index: None, offset: 8 };
        self.rm(0, true, 0x3b, RDX, expected, false);
        self.code.extend([0x0f, 0x85]); // JNE
        self.distance(self.around.look_up);
        self.code.extend([0xc2, 8, 0]); // RET 8
    }

    /// Goes to the block at the address in RDX when the table has it. As a call, it is as in [`Block::call`].
    fn look_up(&mut self, call: Option<(Reg, u64)>) {
        self.mov(false, RAX, RDX);
        self.shift(false, 4, RAX, 2);
        self.byte(0x25); // AND EAX
        self.code.extend((16 * ENTRIES as u32 - 16).to_le_bytes());
        let Address { base, offset, .. } = Self::table(WORD_ENTRIES);
        let entry = Address { base, index: Some((RAX, 0)), offset };
        self.rm(0, true, 0x3b, RDX, entry, false);
        self.code.extend([0x0f, 0x85]); // JNE
        self.distance(self.around.miss);
        let code = Address { offset: offset + 8, ..entry };
        if let Some((link, next)) = call {
            self.push(link);
            self.rm(0, false, 0xff, 2, code, false); // CALL
            self.go_on(next);
        } else {
            self.rm(0, false, 0xff, 4, code, false); // JMP
        }
    }
}
