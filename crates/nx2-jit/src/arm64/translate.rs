//! ARM64-to-ARM64 passthrough block translator.
//!
//! Emits native AArch64 machine code directly from guest AArch64 instructions:
//! - Pure FP/NEON/crypto ops (touching only `V0..V31`, `NZCV`, `FPCR`, `FPSR`) are emitted verbatim.
//! - Integer ALU and GPR<->FP/SIMD ops rewrite only spilled GPR fields (`X16..X18`, `X24..X30`,
//!   guest `SP`) via scratch registers `TMP0`/`TMP1`/`TMP2` without clobbering `NZCV`.
//! - Loads, stores, pairs, structures, literals, and `LDAR`/`STLR` compute guest EA, strip TBI0,
//!   bounds-check to the 39-bit address space (redirecting out-of-range accesses to the `PROT_NONE`
//!   guard at `X28 - 4096` without touching `NZCV`), and execute natively through `X28`.
//! - Branches use direct 1-instruction `B` block chaining and a lock-free 64K-entry `Table` lookup.

use std::mem::offset_of;

use nx2_cpu::{Exclusive, Op, ThreadContext, decode};
use nx2_types::COUNTER_HZ;

use super::HostFeatures;
use super::encode::{
    Encoder, REG_BUDGET, REG_CTX, REG_TABLE, REG_VIEW, SP, TMP0, TMP1, TMP2, XZR, is_resident,
};

/// Longest block in guest instructions.
pub const LONGEST: usize = 64;

/// Guest address space width in bits (512 GiB).
pub const ADDRESS_BITS: u32 = 39;

/// Exit reasons returned in `X0` (low byte) with optional payload in bits `8..`.
pub const EXIT_GO_ON: u64 = 0;
pub const EXIT_SVC: u64 = 1;
pub const EXIT_BRK: u64 = 2;
pub const EXIT_LINK: u64 = 3;
pub const EXIT_FAULT: u64 = 4;
pub const EXIT_LATE: u64 = 5;
#[cfg(target_os = "macos")]
pub const EXIT_MEM_MISS: u64 = 6;

/// Number of entries in each core's indirect branch table (must be a power of 2; 65536 = 1 MiB).
pub const TABLE_ENTRIES: usize = 0x1_0000;
/// Header words before `entries[0]` in `Table` (`budget`, `host_sp`, `host_fp`, `fast_table`).
pub const TABLE_HEADER_WORDS: usize = 4;
pub const TABLE_WORDS: usize = TABLE_HEADER_WORDS + 2 * TABLE_ENTRIES;

/// Offsets from `X26` (`&table.entries[0]`) to header fields (all fit in 9-bit `STUR`/`LDUR`).
pub const OFF_TABLE_BUDGET: i32 = -32;
pub const OFF_TABLE_HOST_SP: i32 = -24;
pub const OFF_TABLE_HOST_FP: i32 = -16;
#[cfg(target_os = "macos")]
pub const OFF_TABLE_FAST_TABLE: i32 = -8;

// System register encodings (`S3_op1_Cn_Cm_op2`, matching `nx2-cpu/src/interpreter/system.rs`).
const fn sysreg(op1: u32, n: u32, m: u32, op2: u32) -> u32 {
    1 << 14 | op1 << 11 | n << 7 | m << 3 | op2
}
const CTR_EL0: u32 = sysreg(3, 0, 0, 1);
const DCZID_EL0: u32 = sysreg(3, 0, 0, 7);
const NZCV_REG: u32 = sysreg(3, 4, 2, 0);
const FPCR_REG: u32 = sysreg(3, 4, 4, 0);
const TPIDR_EL0: u32 = sysreg(3, 13, 0, 2);
const TPIDRRO_EL0: u32 = sysreg(3, 13, 0, 3);
const CNTFRQ_EL0: u32 = sysreg(3, 14, 0, 0);

const CTR_VALUE: u64 = 0x8444_c004;
const DCZID_VALUE: u64 = 4;

#[inline]
pub const fn bits(word: u32, low: u32, count: u32) -> u32 {
    word >> low & ((1 << count) - 1)
}

#[inline]
pub const fn bit(word: u32, n: u32) -> bool {
    word >> n & 1 == 1
}

#[inline]
pub const fn sign_extend(value: u32, size: u32) -> i64 {
    ((value as i64) << (64 - size)) >> (64 - size)
}

/// Byte offset inside `ThreadContext` for guest GPR `reg` (`0..=30`, or `31` = guest `SP`).
#[inline]
const fn ctx_gpr_off(reg: u32) -> usize {
    if reg < 31 {
        offset_of!(ThreadContext, x) + (reg as usize) * 8
    } else {
        offset_of!(ThreadContext, sp)
    }
}

/// Total bytes accessed by `LD1..LD4` / `ST1..ST4` (`Structures` / `StructureElement`).
pub fn structure_size(op: Op, word: u32) -> u32 {
    if op == Op::Structures {
        let count = match bits(word, 12, 4) {
            0b0000 | 0b0010 => 4,
            0b0100 | 0b0110 => 3,
            0b0111 => 1,
            _ => 2,
        };
        count * if bit(word, 30) { 16 } else { 8 }
    } else {
        let registers = (bits(word, 13, 1) << 1 | bits(word, 21, 1)) + 1;
        let scale = match bits(word, 14, 2) {
            0 => 0,
            1 => 1,
            2 if bit(word, 10) => 3,
            2 => 2,
            _ => bits(word, 10, 2),
        };
        registers << scale
    }
}

/// One guest instruction in a trace.
#[derive(Clone, Copy)]
pub struct Step {
    pub pc: u64,
    pub word: u32,
    pub op: Op,
}

/// A straight-line (plus inlined unconditional `B`/`BL`) guest block to translate.
#[derive(Clone, Default)]
pub struct Trace {
    pub steps: Vec<Step>,
    pub parts: Vec<(u64, u64)>,
}

impl Trace {
    pub fn build(pc: u64, word: impl Fn(u64) -> Option<u32>, features: HostFeatures) -> Self {
        let mut trace = Self::default();
        let mut at = pc;
        while trace.steps.len() < LONGEST {
            let Some(w) = word(at) else { break };
            let Some(op) = decode(w).filter(|&op| can(op, w, features)) else { break };
            trace.depends(at, 4);
            let step = Step { pc: at, word: w, op };
            let next = at.wrapping_add(4);
            match op {
                Op::B => {
                    let target = at.wrapping_add_signed(sign_extend(bits(w, 0, 26), 26) << 2);
                    let seen = target == at || trace.steps.iter().any(|s| s.pc == target);
                    trace.steps.push(step);
                    if seen {
                        break;
                    }
                    at = target;
                }
                Op::BCond | Op::Cbz | Op::Tbz | Op::BranchReg | Op::Svc | Op::Brk => {
                    trace.steps.push(step);
                    break;
                }
                _ => {
                    trace.steps.push(step);
                    at = next;
                }
            }
        }
        trace
    }

    fn depends(&mut self, at: u64, size: u64) {
        if let Some(last) = self.parts.last_mut()
            && last.0 + last.1 == at
        {
            last.1 += size;
        } else {
            self.parts.push((at, size));
        }
    }
}

/// Whether `word` (decoded as `op`) is translated natively by the ARM64 passthrough JIT.
pub fn can(op: Op, word: u32, f: HostFeatures) -> bool {
    match op {
        // Integer & branch instructions.
        Op::Adr
        | Op::AddSubImm
        | Op::LogicImm
        | Op::MovWide
        | Op::Bitfield
        | Op::Extr
        | Op::B
        | Op::BCond
        | Op::Cbz
        | Op::Tbz
        | Op::BranchReg
        | Op::Svc
        | Op::Brk
        | Op::Hint
        | Op::Clrex
        | Op::LogicShift
        | Op::AddSubShift
        | Op::AddSubExt
        | Op::AdcSbc
        | Op::CondCmp
        | Op::CondSel
        | Op::Div
        | Op::ShiftReg
        | Op::Rbit
        | Op::Rev
        | Op::Clz
        | Op::Cls
        | Op::Madd
        | Op::MaddLong
        | Op::MulHigh => true,

        // DMB/DSB translated to `dmb ish`; ISB (`bits(5,3) == 6`) left to interpreter.
        Op::Barrier => bits(word, 5, 3) != 6,
        Op::Cfinv | Op::Rmif | Op::Setf => f.flagm,
        Op::Xaflag | Op::Axflag => f.flagm2,
        Op::Crc32 => f.crc32,

        Op::Mrs => matches!(
            bits(word, 5, 15),
            CTR_EL0 | DCZID_EL0 | NZCV_REG | FPCR_REG | TPIDR_EL0 | TPIDRRO_EL0 | CNTFRQ_EL0
        ),
        Op::Msr => matches!(bits(word, 5, 15), NZCV_REG | TPIDR_EL0),

        // Memory instructions.
        Op::Ldar
        | Op::Stlr
        | Op::LdrLit
        | Op::LdrLitSimd
        | Op::Prfm
        | Op::LdStUnscaled
        | Op::LdStReg
        | Op::LdStUnsigned
        | Op::LdStSimdUnscaled
        | Op::LdStSimdIndexed
        | Op::LdStSimdReg
        | Op::LdStSimdUnsigned
        | Op::Structures
        | Op::StructureElement => true,
        Op::LdStIndexed => {
            let (t, n) = (bits(word, 0, 5), bits(word, 5, 5));
            !(n == t && n != 31)
        }
        Op::Pair => {
            let (first, second, n) = (bits(word, 0, 5), bits(word, 10, 5), bits(word, 5, 5));
            let (load, write_back) = (bit(word, 22), bits(word, 23, 2) & 1 == 1);
            !(load && first == second || write_back && n != 31 && (n == first || n == second))
        }
        Op::PairSimd => {
            let (first, second) = (bits(word, 0, 5), bits(word, 10, 5));
            !(bit(word, 22) && first == second)
        }

        // Scalar FP (FCVT F16<->F32/F64 is base ARMv8.0; other FP16 ops require FEAT_FP16).
        Op::Fcvt => true,
        Op::FmovReg
        | Op::FabsScalar
        | Op::FnegScalar
        | Op::FsqrtScalar
        | Op::FrintScalar
        | Op::FmulScalar
        | Op::FdivScalar
        | Op::FaddScalar
        | Op::FsubScalar
        | Op::FmaxScalar
        | Op::FminScalar
        | Op::FmaxnmScalar
        | Op::FminnmScalar
        | Op::FnmulScalar
        | Op::FmaddScalar
        | Op::Fcmp
        | Op::Fccmp
        | Op::Fcsel
        | Op::FmovImm
        | Op::FcvtInt
        | Op::CvtfInt
        | Op::FmovGen
        | Op::FcvtFixed
        | Op::CvtfFixed => bits(word, 22, 2) != 3 || f.fp16,

        // NEON 3-reg same FP (bit 21 == 0 is FP16).
        Op::Fmaxnm
        | Op::Fminnm
        | Op::FmaxnmPair
        | Op::FminnmPair
        | Op::Fmla
        | Op::Fmls
        | Op::Fadd
        | Op::Fsub
        | Op::FaddPair
        | Op::Fabd
        | Op::Fmulx
        | Op::Fmul
        | Op::Fcmeq
        | Op::Fcmge
        | Op::Fcmgt
        | Op::Facge
        | Op::Facgt
        | Op::Fmax
        | Op::Fmin
        | Op::FmaxPair
        | Op::FminPair
        | Op::Frecps
        | Op::Frsqrts
        | Op::Fdiv => bit(word, 21) || f.fp16,

        // NEON 2-reg FP (bit 20 == 1 is FP16).
        Op::Frintn
        | Op::Frintp
        | Op::Frintm
        | Op::Frintz
        | Op::Frinta
        | Op::Frintx
        | Op::Frinti
        | Op::Fcvtns
        | Op::Fcvtps
        | Op::Fcvtms
        | Op::Fcvtzs
        | Op::Fcvtas
        | Op::Cvtf
        | Op::Frecpe
        | Op::Frsqrte
        | Op::Frecpx
        | Op::Fsqrt
        | Op::FcmgtZero
        | Op::FcmgeZero
        | Op::FcmeqZero
        | Op::FcmleZero
        | Op::FcmltZero
        | Op::Fabs
        | Op::Fneg => !bit(word, 20) || f.fp16,

        // NEON across/pair FP (bit 29 == 0 is FP16).
        Op::FmaxnmAcross
        | Op::FmaxAcross
        | Op::FmaxnmpScalar
        | Op::FaddpScalar
        | Op::FmaxpScalar => bit(word, 29) || f.fp16,

        // NEON fixed-point FP (immh < 4 is FP16).
        Op::CvtfFixedVector | Op::FcvtFixedVector => bits(word, 19, 4) >= 4 || f.fp16,

        // NEON by-element FP (bit 23 == 0 is FP16).
        Op::FmlaFmlsElement | Op::FmulElement | Op::FmulxElement => bit(word, 23) || f.fp16,

        // NEON modified immediate (FMOV .4h/.8h requires FEAT_FP16).
        Op::ModifiedImm => !(!bit(word, 29) && bits(word, 12, 4) == 0xf) || f.fp16,

        // Optional NEON & crypto extensions.
        Op::Qrdmlah | Op::QrdmlahElement => f.rdm,
        Op::Dot | Op::DotElement => f.dotprod,
        Op::Aes => f.aes,
        Op::Pmull => bits(word, 22, 2) != 3 || f.pmull,
        Op::Sha1Three | Op::Sha1su0 | Op::Sha1h | Op::Sha1su1 => f.sha1,
        Op::Sha256h | Op::Sha256su1 | Op::Sha256su0 => f.sha256,

        // All base ARMv8.0 integer NEON instructions.
        Op::Hadd
        | Op::Qadd
        | Op::Rhadd
        | Op::Logic
        | Op::Hsub
        | Op::Qsub
        | Op::Cmgt
        | Op::Cmge
        | Op::Shl
        | Op::Qshl
        | Op::Rshl
        | Op::Qrshl
        | Op::MaxInt
        | Op::MinInt
        | Op::Abd
        | Op::Aba
        | Op::AddSub
        | Op::CmtstCmeq
        | Op::MlaMls
        | Op::Mul
        | Op::Pmul
        | Op::MaxPair
        | Op::MinPair
        | Op::Qdmulh
        | Op::AddPair
        | Op::AddSubLong
        | Op::AddSubWide
        | Op::AddSubHighNarrow
        | Op::AbalAbdl
        | Op::MlalMlsl
        | Op::Mull
        | Op::Qdmlal
        | Op::Qdmull
        | Op::Rev64
        | Op::Rev32Vector
        | Op::Rev16Vector
        | Op::AddLongPair
        | Op::AdalpPair
        | Op::QaddOther
        | Op::ClsClz
        | Op::Cnt
        | Op::Not
        | Op::RbitVector
        | Op::QabsQneg
        | Op::CmgtCmgeZero
        | Op::CmeqCmleZero
        | Op::CmltZero
        | Op::AbsNeg
        | Op::Xtn
        | Op::Qxtun
        | Op::Shll
        | Op::Qxtn
        | Op::Fcvtn
        | Op::Fcvtl
        | Op::Fcvtxn
        | Op::RecipEstimateInt
        | Op::AddLongAcross
        | Op::MaxAcross
        | Op::MinAcross
        | Op::AddAcross
        | Op::AddpScalar
        | Op::DupElement
        | Op::DupScalar
        | Op::DupGeneral
        | Op::Smov
        | Op::Umov
        | Op::InsGeneral
        | Op::InsElement
        | Op::Ext
        | Op::Table
        | Op::Uzp
        | Op::Trn
        | Op::Zip
        | Op::ShrImm
        | Op::SraImm
        | Op::RshrImm
        | Op::RsraImm
        | Op::Sri
        | Op::ShlSli
        | Op::Qshlu
        | Op::QshlImm
        | Op::Shrn
        | Op::Qshrun
        | Op::Qshrn
        | Op::Shll2
        | Op::MlaMlsElement
        | Op::MulElement
        | Op::MlalMlslElement
        | Op::MullElement
        | Op::QdmlalElement
        | Op::QdmullElement
        | Op::QdmulhElement => true,

        // Exclusives, LSE atomics, PAuth, MTE, DC/IC, and unknown system ops stay in interpreter.
        Op::Ldxr
        | Op::Stxr
        | Op::Ldxp
        | Op::Stxp
        | Op::Cas
        | Op::Casp
        | Op::AtomicOp
        | Op::Ldra
        | Op::Pac
        | Op::Pacga
        | Op::AddgSubg
        | Op::Irg
        | Op::Gmi
        | Op::Subp
        | Op::Stg
        | Op::Ldg
        | Op::Stgp
        | Op::DcZva
        | Op::DcClean
        | Op::IcIvau => false,
    }
}

/// Shared runtime trampolines placed at offset 0 of the code cache.
pub struct Shared {
    pub code: Vec<u8>,
    pub enter: usize,
    pub exit: usize,
    pub lookup: usize,
}

/// Generates `enter_jit`, `exit_jit`, and `shared_lookup`.
pub fn shared() -> Shared {
    let mut e = Encoder::new();
    let off_v = offset_of!(ThreadContext, v) as i32;
    let off_nzcv = offset_of!(ThreadContext, nzcv);
    let off_fpcr = offset_of!(ThreadContext, fpcr);
    let off_fpsr = offset_of!(ThreadContext, fpsr);
    let off_pc = offset_of!(ThreadContext, pc);

    // 1. enter_jit(ctx: X0, view: X1, table_entries: X2, budget: X3, block: X4) -> X0
    let enter = e.byte_len();
    e.stp_x_pre(29, 30, SP, -176);
    e.mov_from_sp(29);
    e.stp_x(19, 20, SP, 16);
    e.stp_x(21, 22, SP, 32);
    e.stp_x(23, 24, SP, 48);
    e.stp_x(25, 26, SP, 64);
    e.stp_x(27, 28, SP, 80);
    e.stp_d(8, 9, SP, 96);
    e.stp_d(10, 11, SP, 112);
    e.stp_d(12, 13, SP, 128);
    e.stp_d(14, 15, SP, 144);
    e.mrs_fpcr(TMP1);
    e.str_u64(TMP1, SP, 160);

    e.mov_reg(REG_CTX, 0);
    e.mov_reg(REG_VIEW, 1);
    e.mov_reg(REG_TABLE, 2);
    e.mov_reg(REG_BUDGET, 3);
    e.mov_reg(TMP0, 4);

    e.mov_from_sp(TMP1);
    e.stur_u64(TMP1, REG_TABLE, OFF_TABLE_HOST_SP);
    e.stur_u64(29, REG_TABLE, OFF_TABLE_HOST_FP);

    for pair in 0..16_u32 {
        e.ldp_q(pair * 2, pair * 2 + 1, REG_CTX, off_v + (pair as i32) * 32);
    }
    e.ldr_u32(TMP1, REG_CTX, off_nzcv);
    e.msr_nzcv(TMP1);
    e.ldr_u32(TMP1, REG_CTX, off_fpcr);
    e.msr_fpcr(TMP1);
    e.msr_fpsr(XZR);

    for pair in 0..8_u32 {
        e.ldp_x(pair * 2, pair * 2 + 1, REG_CTX, (pair as i32) * 16);
    }
    e.ldp_x(19, 20, REG_CTX, 19 * 8);
    e.ldp_x(21, 22, REG_CTX, 21 * 8);
    e.ldr_u64(23, REG_CTX, 23 * 8);

    e.br(TMP0);

    // 2. exit_jit (expects exit code in TMP0 = X16)
    let exit = e.byte_len();
    for pair in 0..8_u32 {
        e.stp_x(pair * 2, pair * 2 + 1, REG_CTX, (pair as i32) * 16);
    }
    e.stp_x(19, 20, REG_CTX, 19 * 8);
    e.stp_x(21, 22, REG_CTX, 21 * 8);
    e.str_u64(23, REG_CTX, 23 * 8);

    e.mrs_nzcv(TMP1);
    e.str_u32(TMP1, REG_CTX, off_nzcv);
    e.mrs_fpsr(TMP1);
    e.ldr_u32(TMP2, REG_CTX, off_fpsr);
    e.orr_reg32(TMP2, TMP2, TMP1);
    e.str_u32(TMP2, REG_CTX, off_fpsr);

    for pair in 0..16_u32 {
        e.stp_q(pair * 2, pair * 2 + 1, REG_CTX, off_v + (pair as i32) * 32);
    }

    e.stur_u64(REG_BUDGET, REG_TABLE, OFF_TABLE_BUDGET);

    e.ldr_u64(TMP1, SP, 160);
    e.msr_fpcr(TMP1);
    e.mov_reg(0, TMP0);

    e.ldp_d(14, 15, SP, 144);
    e.ldp_d(12, 13, SP, 128);
    e.ldp_d(10, 11, SP, 112);
    e.ldp_d(8, 9, SP, 96);
    e.ldp_x(27, 28, SP, 80);
    e.ldp_x(25, 26, SP, 64);
    e.ldp_x(23, 24, SP, 48);
    e.ldp_x(21, 22, SP, 32);
    e.ldp_x(19, 20, SP, 16);
    e.ldp_x_post(29, 30, SP, 176);
    e.ret();

    // 3. shared_lookup (expects target guest PC in TMP0 = X16; preserves NZCV!)
    let lookup = e.byte_len();
    // index = (pc >> 2) & 0xffff; entry = &table.entries[index]
    e.ubfx(TMP1, TMP0, 2, 16);
    e.add_reg_lsl(TMP1, REG_TABLE, TMP1, 4);
    e.ldp_x(TMP2, TMP1, TMP1, 0);
    e.eor_reg(TMP2, TMP2, TMP0);
    e.cbnz(true, TMP2, 2); // miss -> +2 words
    e.br(TMP1);
    // miss: store target PC and exit EXIT_GO_ON
    e.str_u64(TMP0, REG_CTX, off_pc);
    e.movz(TMP0, EXIT_GO_ON as u16, 0);
    let delta = ((exit as isize) - (e.byte_len() as isize)) / 4;
    e.b(delta as i32);

    Shared { code: e.into_bytes(), enter, exit, lookup }
}

/// Fault site inside a compiled block.
#[derive(Clone, Copy)]
pub struct Place {
    /// Byte offset of the faulting memory instruction from the block start.
    pub at: u32,
    /// Guest instruction index inside the block (`0..len`).
    pub index: u8,
}

/// A patchable direct branch (`B`) inside a block.
#[derive(Clone, Copy)]
pub struct LinkSpec {
    /// Byte offset of the `B` instruction from the block start.
    pub at: usize,
    /// Byte offset of its unlinked stub from the block start.
    pub stub: usize,
}

/// Compiled output of a block.
pub struct Translated {
    pub code: Vec<u8>,
    pub links: Vec<LinkSpec>,
    pub places: Vec<Place>,
}

/// Addresses surrounding a block being compiled.
#[derive(Clone, Copy)]
pub struct Around {
    pub block_addr: usize,
    pub exit_addr: usize,
    pub lookup_addr: usize,
    pub first_link_id: u32,
}

/// One pending link stub to emit at the cold tail of the block.
struct PendingLink {
    branch_idx: usize,
    target_pc: u64,
    link_id: u32,
}

/// Branch kind targeting a cold memory-miss stub on 16 KiB macOS Soft-TLB.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
enum MissBranch {
    Cbnz { idx: usize, reg: u32 },
    Tbnz { idx: usize, reg: u32, bit: u32 },
    Tbz { idx: usize, reg: u32, bit: u32 },
}

/// Cold non-signal memory-miss exit stub (avoids kernel `SIGBUS` on macOS).
#[cfg(target_os = "macos")]
struct PendingMiss {
    step_index: u8,
    step_pc: u64,
    branches: Vec<MissBranch>,
}

struct Builder {
    e: Encoder,
    around: Around,
    #[cfg(not(target_os = "macos"))]
    features: HostFeatures,
    places: Vec<Place>,
    pending_links: Vec<PendingLink>,
    #[cfg(target_os = "macos")]
    pending_misses: Vec<PendingMiss>,
    next_link_id: u32,
}

impl Builder {
    fn new(around: Around, features: HostFeatures) -> Self {
        #[cfg(target_os = "macos")]
        let _ = features;
        Self {
            e: Encoder::new(),
            around,
            #[cfg(not(target_os = "macos"))]
            features,
            places: Vec::new(),
            pending_links: Vec::new(),
            #[cfg(target_os = "macos")]
            pending_misses: Vec::new(),
            next_link_id: around.first_link_id,
        }
    }

    fn emit_b_abs(&mut self, target_addr: usize) {
        let cur_addr = self.around.block_addr + self.e.byte_len();
        let delta = ((target_addr as isize) - (cur_addr as isize)) / 4;
        self.e.b(delta as i32);
    }

    fn emit_link_branch(&mut self, target_pc: u64) {
        let branch_idx = self.e.pos();
        let link_id = self.next_link_id;
        self.next_link_id += 1;
        self.e.b(0); // patched once stub is emitted
        self.pending_links.push(PendingLink { branch_idx, target_pc, link_id });
    }

    /// Loads guest GPR `reg` (or guest SP if `is_sp && reg == 31`) into `dst` (never clobbers NZCV).
    fn load_guest(&mut self, dst: u32, reg: u32, is_sp: bool) {
        if reg == 31 && !is_sp {
            self.e.movz(dst, 0, 0);
        } else if reg < 31 && is_resident(reg) {
            self.e.mov_reg(dst, reg);
        } else {
            self.e.ldr_u64(dst, REG_CTX, ctx_gpr_off(reg));
        }
    }

    /// Stores `src` into guest GPR `reg` (or guest SP if `is_sp && reg == 31`) without clobbering NZCV.
    fn store_guest(&mut self, src: u32, reg: u32, is_sp: bool) {
        if reg == 31 && !is_sp {
            return;
        }
        if reg < 31 && is_resident(reg) {
            self.e.mov_reg(reg, src);
        } else {
            self.e.str_u64(src, REG_CTX, ctx_gpr_off(reg));
        }
    }

    /// Returns a host register holding guest `reg` (loading into `scratch` if spilled).
    fn read_reg(&mut self, reg: u32, is_sp: bool, scratch: u32) -> u32 {
        if reg == 31 && !is_sp {
            XZR
        } else if reg < 31 && is_resident(reg) {
            reg
        } else {
            self.e.ldr_u64(scratch, REG_CTX, ctx_gpr_off(reg));
            scratch
        }
    }

    /// Rewrites an instruction's GPR fields (up to 3 inputs + optional output, optional RMW output).
    fn emit_remapped(
        &mut self,
        mut word: u32,
        inputs: &[(u32, bool)],
        output: Option<(u32, bool)>,
        rmw_output: bool,
    ) {
        const SCRATCH: [u32; 3] = [TMP0, TMP1, TMP2];
        let mut used: [(u32, bool, u32); 3] = [(0, false, 0); 3];
        let mut n_used = 0usize;

        let mut map_input = |e: &mut Encoder, word: &mut u32, bit_pos: u32, is_sp: bool| -> u32 {
            let reg = bits(*word, bit_pos, 5);
            if reg == 31 && !is_sp {
                return XZR;
            }
            if reg < 31 && is_resident(reg) {
                return reg;
            }
            for &(g_reg, g_sp, tmp) in &used[..n_used] {
                if g_reg == reg && g_sp == is_sp {
                    *word = (*word & !(0x1f << bit_pos)) | (tmp << bit_pos);
                    return tmp;
                }
            }
            let tmp = SCRATCH[n_used];
            used[n_used] = (reg, is_sp, tmp);
            n_used += 1;
            e.ldr_u64(tmp, REG_CTX, ctx_gpr_off(reg));
            *word = (*word & !(0x1f << bit_pos)) | (tmp << bit_pos);
            tmp
        };

        for &(bit_pos, is_sp) in inputs {
            map_input(&mut self.e, &mut word, bit_pos, is_sp);
        }

        let mut spill_out: Option<(u32, u32)> = None;
        if let Some((out_pos, out_is_sp)) = output {
            let reg = bits(word, out_pos, 5);
            if !(reg == 31 && !out_is_sp) && !(reg < 31 && is_resident(reg)) {
                let tmp = if rmw_output {
                    map_input(&mut self.e, &mut word, out_pos, out_is_sp)
                } else {
                    word = (word & !(0x1f << out_pos)) | (TMP0 << out_pos);
                    TMP0
                };
                spill_out = Some((reg, tmp));
            }
        }

        self.e.emit(word);

        if let Some((reg, tmp)) = spill_out {
            self.e.str_u64(tmp, REG_CTX, ctx_gpr_off(reg));
        }
    }

    /// Strips TBI0 and bounds-checks guest EA in `TMP0` without modifying `NZCV` (4 KiB fastmem).
    /// If `bits[55:39] != 0`, sets `TMP0 = -4096` so `X28 + TMP0` faults inside the `PROT_NONE` guard.
    #[cfg(not(target_os = "macos"))]
    fn resolve_guest_ea(&mut self, _index: usize, _step_pc: u64, _size: u32, _is_write: bool) {
        self.e.and_tbi_mask(TMP0, TMP0);
        self.e.lsr_imm(TMP1, TMP0, ADDRESS_BITS);
        self.e.cbz(true, TMP1, 2); // in range -> skip movn
        self.e.movn(TMP0, 4095, 0); // -4096
    }

    /// Translates guest EA in `TMP0` via the exact 4 KiB `AddressSpace::fast_table()` Soft-TLB
    /// into a 40-bit physical offset in `TMP0` relative to `REG_VIEW = phys_base()`, without
    /// modifying `NZCV`. Any out-of-range, cross-4K-page, unmapped, wrong-permission, or
    /// GPU-tracked access branches directly to a cold `EXIT_MEM_MISS` stub (zero kernel signals!).
    #[cfg(target_os = "macos")]
    fn resolve_guest_ea(&mut self, index: usize, step_pc: u64, size: u32, is_write: bool) {
        let mut branches = Vec::with_capacity(3);

        // 1. Strip TBI0 top byte and check 39-bit address space limit (< 2^39).
        self.e.and_tbi_mask(TMP0, TMP0);
        self.e.lsr_imm(TMP1, TMP0, ADDRESS_BITS);
        let bounds_idx = self.e.pos();
        self.e.cbnz(true, TMP1, 0);
        branches.push(MissBranch::Cbnz { idx: bounds_idx, reg: TMP1 });

        // 2. If size > 1, check 4 KiB page boundary crossing.
        if size > 1 {
            self.e.and_low_mask(TMP1, TMP0, 12);
            self.e.add_imm(TMP1, TMP1, size - 1, false);
            let cross_idx = self.e.pos();
            self.e.tbnz(TMP1, 12, 0);
            branches.push(MissBranch::Tbnz { idx: cross_idx, reg: TMP1, bit: 12 });
        }

        // 3. Look up 4 KiB page entry: entry = fast_table[ea >> 12].
        self.e.ldur_u64(TMP2, REG_TABLE, OFF_TABLE_FAST_TABLE);
        self.e.lsr_imm(TMP1, TMP0, 12);
        self.e.ldr_u64_reg_lsl3(TMP1, TMP2, TMP1);

        // 4. Verify exact 4 KiB fast permission bit (bit 63 = read, bit 62 = write).
        let perm_bit =
            if is_write { nx2_mem::TABLE_FAST_WRITE_BIT } else { nx2_mem::TABLE_FAST_READ_BIT };
        let perm_idx = self.e.pos();
        self.e.tbz(TMP1, perm_bit, 0);
        branches.push(MissBranch::Tbz { idx: perm_idx, reg: TMP1, bit: perm_bit });

        // 5. Merge paddr[39:12] with ea[11:0] and clear flag bits [63:40] -> 40-bit PAddr in TMP0.
        self.e.bfi_low12(TMP1, TMP0);
        self.e.ubfx(TMP0, TMP1, 0, 40);

        self.pending_misses.push(PendingMiss { step_index: index as u8, step_pc, branches });
    }

    /// Emits `Place` right before the next faulting memory instruction.
    fn record_place(&mut self, index: usize) {
        self.places.push(Place { at: self.e.byte_len() as u32, index: index as u8 });
    }

    /// Updates guest base register `rn` (`31` = guest SP) by signed `delta` (after memory op succeeds).
    fn writeback_base(&mut self, rn: u32, delta: i64) {
        if delta == 0 {
            return;
        }
        if rn < 31 && is_resident(rn) {
            self.e.add_signed_imm(rn, rn, delta);
        } else {
            self.e.ldr_u64(TMP0, REG_CTX, ctx_gpr_off(rn));
            self.e.add_signed_imm(TMP0, TMP0, delta);
            self.e.str_u64(TMP0, REG_CTX, ctx_gpr_off(rn));
        }
    }

    fn emit_scalar_ldst(&mut self, index: usize, step_pc: u64, op: Op, word: u32) {
        let simd = matches!(
            op,
            Op::LdStSimdUnsigned | Op::LdStSimdUnscaled | Op::LdStSimdIndexed | Op::LdStSimdReg
        );
        let (rt, rn) = (bits(word, 0, 5), bits(word, 5, 5));
        let scale = bits(word, 30, 2) | if simd { bits(word, 23, 1) << 2 } else { 0 };
        let opc = bits(word, 22, 2);
        let is_load = if simd { bit(word, 22) } else { opc != 0 };

        // Compute guest EA in TMP0.
        let mut writeback: i64 = 0;
        match op {
            Op::LdStUnsigned | Op::LdStSimdUnsigned => {
                let base = self.read_reg(rn, true, TMP0);
                let imm = i64::from(bits(word, 10, 12)) << scale;
                self.e.add_signed_imm(TMP0, base, imm);
            }
            Op::LdStUnscaled | Op::LdStSimdUnscaled => {
                let base = self.read_reg(rn, true, TMP0);
                let imm = sign_extend(bits(word, 12, 9), 9);
                self.e.add_signed_imm(TMP0, base, imm);
            }
            Op::LdStIndexed | Op::LdStSimdIndexed => {
                let base = self.read_reg(rn, true, TMP0);
                let imm = sign_extend(bits(word, 12, 9), 9);
                let pre = bit(word, 11);
                if pre {
                    self.e.add_signed_imm(TMP0, base, imm);
                } else {
                    self.e.mov_reg(TMP0, base);
                }
                writeback = imm;
            }
            Op::LdStReg | Op::LdStSimdReg => {
                let rm = bits(word, 16, 5);
                let option = bits(word, 13, 3);
                let shift = if bit(word, 12) { scale } else { 0 };
                let base = self.read_reg(rn, true, TMP0);
                let idx = self.read_reg(rm, false, TMP1);
                self.e.add_ext(TMP0, base, idx, option, shift);
            }
            _ => unreachable!(),
        }

        self.resolve_guest_ea(index, step_pc, 1_u32 << scale, !is_load);

        if simd {
            // Register-offset SIMD load/store `[X28, TMP0]` (LSL #0).
            let insn = (bits(word, 30, 2) << 30)
                | (0b111100 << 24)
                | (opc << 22)
                | (1 << 21)
                | (TMP0 << 16)
                | (0b011 << 13)
                | (0b10 << 10)
                | (REG_VIEW << 5)
                | rt;
            self.record_place(index);
            self.e.emit(insn);
        } else {
            let spilled_rt = rt < 31 && !is_resident(rt);
            let host_rt = if spilled_rt {
                if !is_load {
                    self.e.ldr_u64(TMP1, REG_CTX, ctx_gpr_off(rt));
                }
                TMP1
            } else {
                rt
            };
            let insn = (bits(word, 30, 2) << 30)
                | (0b111000 << 24)
                | (opc << 22)
                | (1 << 21)
                | (TMP0 << 16)
                | (0b011 << 13)
                | (0b10 << 10)
                | (REG_VIEW << 5)
                | host_rt;
            self.record_place(index);
            self.e.emit(insn);
            if is_load && spilled_rt {
                self.e.str_u64(TMP1, REG_CTX, ctx_gpr_off(rt));
            }
        }

        if writeback != 0 {
            self.writeback_base(rn, writeback);
        }
    }

    fn emit_pair(&mut self, index: usize, step_pc: u64, op: Op, word: u32) {
        let simd = op == Op::PairSimd;
        let opc = bits(word, 30, 2);
        let size: i64 = if simd {
            4 << opc
        } else if opc == 2 {
            8
        } else {
            4
        };
        let (rt1, rt2, rn) = (bits(word, 0, 5), bits(word, 10, 5), bits(word, 5, 5));
        let is_load = bit(word, 22);
        let mode = bits(word, 23, 2);
        let write_back = mode & 1 == 1;
        let imm = sign_extend(bits(word, 15, 7), 7) * size;

        let base = self.read_reg(rn, true, TMP0);
        if mode == 1 {
            self.e.mov_reg(TMP0, base);
        } else {
            self.e.add_signed_imm(TMP0, base, imm);
        }
        self.resolve_guest_ea(index, step_pc, (2 * size) as u32, !is_load);
        self.e.add_reg_lsl(TMP0, REG_VIEW, TMP0, 0);

        if simd {
            // Signed-offset 0 SIMD LDP/STP `[TMP0]`.
            let insn = (opc << 30)
                | (0b1011010 << 23)
                | (u32::from(is_load) << 22)
                | (rt2 << 10)
                | (TMP0 << 5)
                | rt1;
            self.record_place(index);
            self.e.emit(insn);
        } else if is_load {
            // Load into TMP1, TMP2 first so a fault on the second word never clobbers guest Rt1.
            let insn = (opc << 30) | (0b10100101 << 22) | (TMP2 << 10) | (TMP0 << 5) | TMP1;
            self.record_place(index);
            self.e.emit(insn);
            self.store_guest(TMP1, rt1, false);
            self.store_guest(TMP2, rt2, false);
        } else {
            let src1 = self.read_reg(rt1, false, TMP1);
            let src2 = self.read_reg(rt2, false, TMP2);
            let insn = (opc << 30) | (0b10100100 << 22) | (src2 << 10) | (TMP0 << 5) | src1;
            self.record_place(index);
            self.e.emit(insn);
        }

        if write_back {
            self.writeback_base(rn, imm);
        }
    }

    fn emit_structure(&mut self, index: usize, step_pc: u64, op: Op, word: u32) {
        let rn = bits(word, 5, 5);
        let post_index = bit(word, 23);
        let is_load = bit(word, 22);
        let total = structure_size(op, word);
        let base = self.read_reg(rn, true, TMP0);
        self.e.mov_reg(TMP0, base);
        self.resolve_guest_ea(index, step_pc, total, !is_load);
        self.e.add_reg_lsl(TMP0, REG_VIEW, TMP0, 0);

        // Emit the non-post-index LD1..LD4 / ST1..ST4 with base = TMP0.
        let insn = (word & !(1 << 23) & !(0x1f << 16) & !(0x1f << 5)) | (TMP0 << 5);
        self.record_place(index);
        self.e.emit(insn);

        if post_index {
            let rm = bits(word, 16, 5);
            if rm == 31 {
                let total = i64::from(structure_size(op, word));
                self.writeback_base(rn, total);
            } else {
                let inc = self.read_reg(rm, false, TMP1);
                if rn < 31 && is_resident(rn) {
                    self.e.add_reg_lsl(rn, rn, inc, 0);
                } else {
                    self.e.ldr_u64(TMP0, REG_CTX, ctx_gpr_off(rn));
                    self.e.add_reg_lsl(TMP0, TMP0, inc, 0);
                    self.e.str_u64(TMP0, REG_CTX, ctx_gpr_off(rn));
                }
            }
        }
    }

    fn emit_ldr_lit(&mut self, index: usize, simd: bool, pc: u64, word: u32) {
        let rt = bits(word, 0, 5);
        let ea = pc.wrapping_add_signed(sign_extend(bits(word, 5, 19), 19) << 2);
        let access_size = if simd {
            4_u32 << bits(word, 30, 2)
        } else if bits(word, 30, 2) == 1 {
            8
        } else {
            4
        };
        #[cfg(target_os = "macos")]
        {
            self.e.mov_imm64(TMP0, ea);
            self.resolve_guest_ea(index, pc, access_size, false);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = access_size;
            let untagged = ea & (u64::MAX >> 8);
            if untagged >= (1_u64 << ADDRESS_BITS) {
                self.e.movn(TMP0, 4095, 0);
            } else {
                self.e.mov_imm64(TMP0, untagged);
            }
        }

        if simd {
            let opc = bits(word, 30, 2); // 0=S, 1=D, 2=Q
            let (size_field, opc_field) = match opc {
                0 => (2_u32, 1_u32), // LDR St
                1 => (3_u32, 1_u32), // LDR Dt
                _ => (0_u32, 3_u32), // LDR Qt
            };
            let insn = (size_field << 30)
                | (0b111100 << 24)
                | (opc_field << 22)
                | (1 << 21)
                | (TMP0 << 16)
                | (0b011 << 13)
                | (0b10 << 10)
                | (REG_VIEW << 5)
                | rt;
            self.record_place(index);
            self.e.emit(insn);
        } else {
            let opc = bits(word, 30, 2); // 0=W, 1=X, 2=SW
            let (size_field, opc_field) = match opc {
                0 => (2_u32, 1_u32), // LDR Wt
                1 => (3_u32, 1_u32), // LDR Xt
                _ => (2_u32, 2_u32), // LDRSW Xt
            };
            let spilled_rt = rt < 31 && !is_resident(rt);
            let host_rt = if spilled_rt { TMP1 } else { rt };
            let insn = (size_field << 30)
                | (0b111000 << 24)
                | (opc_field << 22)
                | (1 << 21)
                | (TMP0 << 16)
                | (0b011 << 13)
                | (0b10 << 10)
                | (REG_VIEW << 5)
                | host_rt;
            self.record_place(index);
            self.e.emit(insn);
            if spilled_rt {
                self.e.str_u64(TMP1, REG_CTX, ctx_gpr_off(rt));
            }
        }
    }

    fn emit_ldar_stlr(&mut self, index: usize, step_pc: u64, is_load: bool, word: u32) {
        let (rt, rn) = (bits(word, 0, 5), bits(word, 5, 5));
        let scale = bits(word, 30, 2);
        let base = self.read_reg(rn, true, TMP0);
        self.e.mov_reg(TMP0, base);
        self.resolve_guest_ea(index, step_pc, 1_u32 << scale, !is_load);
        // On non-macOS hosts without FEAT_LSE2, redirect unaligned ordered accesses to guard -> interpreter.
        #[cfg(not(target_os = "macos"))]
        if !self.features.lse2 && scale != 0 {
            self.e.and_low_mask(TMP1, TMP0, scale);
            self.e.cbz(true, TMP1, 2);
            self.e.movn(TMP0, 4095, 0);
        }
        self.e.add_reg_lsl(TMP0, REG_VIEW, TMP0, 0);

        let spilled_rt = rt < 31 && !is_resident(rt);
        let host_rt = if spilled_rt {
            if !is_load {
                self.e.ldr_u64(TMP1, REG_CTX, ctx_gpr_off(rt));
            }
            TMP1
        } else {
            rt
        };
        let insn = if is_load {
            (scale << 30) | 0x08df_fc00 | (TMP0 << 5) | host_rt
        } else {
            (scale << 30) | 0x089f_fc00 | (TMP0 << 5) | host_rt
        };
        self.record_place(index);
        self.e.emit(insn);
        if is_load && spilled_rt {
            self.e.str_u64(TMP1, REG_CTX, ctx_gpr_off(rt));
        }
    }

    fn emit_step(&mut self, index: usize, step: Step, is_last: bool) {
        let w = step.word;
        match step.op {
            Op::Hint | Op::Prfm => {}
            Op::Barrier => self.e.dmb_ish(),
            Op::Clrex => {
                let off = offset_of!(ThreadContext, exclusive) + offset_of!(Exclusive, size);
                self.e.strb_u8(XZR, REG_CTX, off);
            }
            Op::Adr => {
                let rd = bits(w, 0, 5);
                if rd != 31 {
                    let offset = sign_extend(bits(w, 5, 19) << 2 | bits(w, 29, 2), 21);
                    let addr = if bit(w, 31) {
                        (step.pc & !0xfff).wrapping_add_signed(offset << 12)
                    } else {
                        step.pc.wrapping_add_signed(offset)
                    };
                    if is_resident(rd) {
                        self.e.mov_imm64(rd, addr);
                    } else {
                        self.e.mov_imm64(TMP0, addr);
                        self.e.str_u64(TMP0, REG_CTX, ctx_gpr_off(rd));
                    }
                }
            }
            Op::Mrs => {
                let rt = bits(w, 0, 5);
                if rt != 31 {
                    let dst = if is_resident(rt) { rt } else { TMP0 };
                    match bits(w, 5, 15) {
                        TPIDR_EL0 => {
                            self.e.ldr_u64(dst, REG_CTX, offset_of!(ThreadContext, tpidr_el0))
                        }
                        TPIDRRO_EL0 => {
                            self.e.ldr_u64(dst, REG_CTX, offset_of!(ThreadContext, tpidrro_el0))
                        }
                        CTR_EL0 => self.e.mov_imm64(dst, CTR_VALUE),
                        DCZID_EL0 => self.e.mov_imm64(dst, DCZID_VALUE),
                        CNTFRQ_EL0 => self.e.mov_imm64(dst, COUNTER_HZ),
                        NZCV_REG => self.e.mrs_nzcv(dst),
                        FPCR_REG => self.e.ldr_u32(dst, REG_CTX, offset_of!(ThreadContext, fpcr)),
                        _ => unreachable!(),
                    }
                    if !is_resident(rt) {
                        self.e.str_u64(dst, REG_CTX, ctx_gpr_off(rt));
                    }
                }
            }
            Op::Msr => {
                let rt = bits(w, 0, 5);
                let src = self.read_reg(rt, false, TMP0);
                match bits(w, 5, 15) {
                    TPIDR_EL0 => self.e.str_u64(src, REG_CTX, offset_of!(ThreadContext, tpidr_el0)),
                    NZCV_REG => {
                        self.e.and_nzcv_mask(TMP1, src);
                        self.e.msr_nzcv(TMP1);
                    }
                    _ => unreachable!(),
                }
            }

            // GPR ALU ops with register remapping.
            Op::AddSubImm => {
                let d_is_sp = !bit(w, 29);
                self.emit_remapped(w, &[(5, true)], Some((0, d_is_sp)), false);
            }
            Op::AddSubExt => {
                let d_is_sp = !bit(w, 29);
                self.emit_remapped(w, &[(5, true), (16, false)], Some((0, d_is_sp)), false);
            }
            Op::AddSubShift
            | Op::LogicShift
            | Op::Extr
            | Op::AdcSbc
            | Op::CondSel
            | Op::Div
            | Op::ShiftReg
            | Op::Crc32
            | Op::MulHigh => {
                self.emit_remapped(w, &[(5, false), (16, false)], Some((0, false)), false);
            }
            Op::LogicImm => {
                let d_is_sp = bits(w, 29, 2) != 3;
                self.emit_remapped(w, &[(5, false)], Some((0, d_is_sp)), false);
            }
            Op::MovWide => {
                let rmw = bits(w, 29, 2) == 3; // MOVK reads Rd
                self.emit_remapped(w, &[], Some((0, false)), rmw);
            }
            Op::Bitfield => {
                let rmw = bits(w, 29, 2) == 1; // BFM reads Rd
                self.emit_remapped(w, &[(5, false)], Some((0, false)), rmw);
            }
            Op::CondCmp => {
                if bit(w, 11) {
                    self.emit_remapped(w, &[(5, false)], None, false);
                } else {
                    self.emit_remapped(w, &[(5, false), (16, false)], None, false);
                }
            }
            Op::Rbit | Op::Rev | Op::Clz | Op::Cls => {
                self.emit_remapped(w, &[(5, false)], Some((0, false)), false);
            }
            Op::Madd | Op::MaddLong => {
                self.emit_remapped(
                    w,
                    &[(5, false), (16, false), (10, false)],
                    Some((0, false)),
                    false,
                );
            }
            Op::Rmif | Op::Setf => {
                self.emit_remapped(w, &[(5, false)], None, false);
            }

            // GPR <-> FP/SIMD conversions and transfers.
            Op::FcvtInt | Op::FcvtFixed | Op::Smov | Op::Umov => {
                self.emit_remapped(w, &[], Some((0, false)), false);
            }
            Op::CvtfInt | Op::CvtfFixed | Op::DupGeneral | Op::InsGeneral => {
                self.emit_remapped(w, &[(5, false)], None, false);
            }
            Op::FmovGen => {
                if bit(w, 16) {
                    // GPR -> FP
                    self.emit_remapped(w, &[(5, false)], None, false);
                } else {
                    // FP -> GPR
                    self.emit_remapped(w, &[], Some((0, false)), false);
                }
            }

            // Memory instructions.
            Op::LdStUnsigned
            | Op::LdStUnscaled
            | Op::LdStIndexed
            | Op::LdStReg
            | Op::LdStSimdUnsigned
            | Op::LdStSimdUnscaled
            | Op::LdStSimdIndexed
            | Op::LdStSimdReg => self.emit_scalar_ldst(index, step.pc, step.op, w),
            Op::Pair | Op::PairSimd => self.emit_pair(index, step.pc, step.op, w),
            Op::Structures | Op::StructureElement => {
                self.emit_structure(index, step.pc, step.op, w)
            }
            Op::LdrLit => self.emit_ldr_lit(index, false, step.pc, w),
            Op::LdrLitSimd => self.emit_ldr_lit(index, true, step.pc, w),
            Op::Ldar => self.emit_ldar_stlr(index, step.pc, true, w),
            Op::Stlr => self.emit_ldar_stlr(index, step.pc, false, w),

            // Control flow.
            Op::B => {
                if bit(w, 31) {
                    // BL: write return address to guest X30.
                    self.e.mov_imm64(TMP0, step.pc.wrapping_add(4));
                    self.e.str_u64(TMP0, REG_CTX, ctx_gpr_off(30));
                }
                if is_last {
                    let target = step.pc.wrapping_add_signed(sign_extend(bits(w, 0, 26), 26) << 2);
                    self.emit_link_branch(target);
                }
            }
            Op::BCond => {
                let cond = bits(w, 0, 4);
                let taken_pc = step.pc.wrapping_add_signed(sign_extend(bits(w, 5, 19), 19) << 2);
                let fall_pc = step.pc.wrapping_add(4);
                if cond >= 14 {
                    self.emit_link_branch(taken_pc);
                } else {
                    self.e.b_cond(cond, 2); // taken -> skip fall_link
                    self.emit_link_branch(fall_pc);
                    self.emit_link_branch(taken_pc);
                }
            }
            Op::Cbz => {
                let wide = bit(w, 31);
                let nz = bit(w, 24);
                let rt = bits(w, 0, 5);
                let taken_pc = step.pc.wrapping_add_signed(sign_extend(bits(w, 5, 19), 19) << 2);
                let fall_pc = step.pc.wrapping_add(4);
                if rt == 31 {
                    self.emit_link_branch(if nz { fall_pc } else { taken_pc });
                } else {
                    let reg = self.read_reg(rt, false, TMP0);
                    if nz {
                        self.e.cbnz(wide, reg, 2);
                    } else {
                        self.e.cbz(wide, reg, 2);
                    }
                    self.emit_link_branch(fall_pc);
                    self.emit_link_branch(taken_pc);
                }
            }
            Op::Tbz => {
                let bit_idx = bits(w, 31, 1) << 5 | bits(w, 19, 5);
                let nz = bit(w, 24);
                let rt = bits(w, 0, 5);
                let taken_pc = step.pc.wrapping_add_signed(sign_extend(bits(w, 5, 14), 14) << 2);
                let fall_pc = step.pc.wrapping_add(4);
                if rt == 31 {
                    self.emit_link_branch(if nz { fall_pc } else { taken_pc });
                } else {
                    let reg = self.read_reg(rt, false, TMP0);
                    if nz {
                        self.e.tbnz(reg, bit_idx, 2);
                    } else {
                        self.e.tbz(reg, bit_idx, 2);
                    }
                    self.emit_link_branch(fall_pc);
                    self.emit_link_branch(taken_pc);
                }
            }
            Op::BranchReg => {
                let kind = bits(w, 21, 2);
                let n = if kind == 2 && bit(w, 11) { 30 } else { bits(w, 5, 5) };
                // Read target before BLR overwrites X30 (handles `BLR X30`).
                self.load_guest(TMP0, n, false);
                if kind == 1 {
                    self.e.mov_imm64(TMP1, step.pc.wrapping_add(4));
                    self.e.str_u64(TMP1, REG_CTX, ctx_gpr_off(30));
                }
                self.emit_b_abs(self.around.lookup_addr);
            }
            Op::Svc => {
                let imm = u64::from(bits(w, 5, 16));
                self.e.mov_imm64(TMP0, step.pc.wrapping_add(4));
                self.e.str_u64(TMP0, REG_CTX, offset_of!(ThreadContext, pc));
                self.e.mov_imm64(TMP0, EXIT_SVC | (imm << 8));
                self.emit_b_abs(self.around.exit_addr);
            }
            Op::Brk => {
                let imm = u64::from(bits(w, 5, 16));
                self.e.mov_imm64(TMP0, step.pc);
                self.e.str_u64(TMP0, REG_CTX, offset_of!(ThreadContext, pc));
                self.e.mov_imm64(TMP0, EXIT_BRK | (imm << 8));
                self.emit_b_abs(self.around.exit_addr);
            }

            // Pure FP / NEON / crypto / flag-only ops: verbatim 1:1 hardware passthrough!
            _ => self.e.emit(w),
        }
    }
}

/// Translates `trace` into native AArch64 machine code.
pub fn block(trace: &Trace, around: Around, features: HostFeatures) -> Translated {
    assert!(!trace.steps.is_empty() && trace.steps.len() <= LONGEST);
    let len = trace.steps.len() as u32;
    let start_pc = trace.steps[0].pc;
    let mut b = Builder::new(around, features);

    // Budget prologue (preserves NZCV!).
    b.e.sub_imm(REG_BUDGET, REG_BUDGET, len, false);
    let late_branch_idx = b.e.pos();
    b.e.tbnz(REG_BUDGET, 63, 0); // patched to exit_late stub below

    let last_idx = trace.steps.len() - 1;
    for (i, &step) in trace.steps.iter().enumerate() {
        b.emit_step(i, step, i == last_idx);
    }

    // If the last instruction did not terminate control flow, chain to fallthrough PC.
    let last = trace.steps[last_idx];
    if !matches!(last.op, Op::B | Op::BCond | Op::Cbz | Op::Tbz | Op::BranchReg | Op::Svc | Op::Brk)
    {
        b.emit_link_branch(last.pc.wrapping_add(4));
    }

    // Cold tail: exit_late stub.
    let late_stub_idx = b.e.pos();
    let late_delta = (late_stub_idx - late_branch_idx) as i32;
    b.e.patch(
        late_branch_idx,
        0x3700_0000 | (1 << 31) | (31 << 19) | (((late_delta as u32) & 0x3fff) << 5) | REG_BUDGET,
    );
    b.e.add_imm(REG_BUDGET, REG_BUDGET, len, false);
    b.e.mov_imm64(TMP0, start_pc);
    b.e.str_u64(TMP0, REG_CTX, offset_of!(ThreadContext, pc));
    b.e.movz(TMP0, EXIT_LATE as u16, 0);
    b.emit_b_abs(around.exit_addr);

    // Cold tail: unlinked branch stubs.
    let mut links = Vec::with_capacity(b.pending_links.len());
    let pending = std::mem::take(&mut b.pending_links);
    for link in pending {
        let stub_idx = b.e.pos();
        let delta = (stub_idx - link.branch_idx) as i32;
        b.e.patch(link.branch_idx, Encoder::encode_b(delta));
        b.e.mov_imm64(TMP0, link.target_pc);
        b.e.str_u64(TMP0, REG_CTX, offset_of!(ThreadContext, pc));
        b.e.mov_imm64(TMP0, EXIT_LINK | (u64::from(link.link_id) << 8));
        b.emit_b_abs(around.exit_addr);
        links.push(LinkSpec { at: link.branch_idx * 4, stub: stub_idx * 4 });
    }

    // Cold tail: non-signal Soft-TLB memory-miss stubs on macOS.
    #[cfg(target_os = "macos")]
    {
        let misses = std::mem::take(&mut b.pending_misses);
        for miss in misses {
            let stub_idx = b.e.pos();
            for br in miss.branches {
                match br {
                    MissBranch::Cbnz { idx, reg } => {
                        let delta = (stub_idx - idx) as i32;
                        b.e.patch(
                            idx,
                            (1 << 31) | 0x3500_0000 | (((delta as u32) & 0x7_ffff) << 5) | reg,
                        );
                    }
                    MissBranch::Tbnz { idx, reg, bit } => {
                        let delta = (stub_idx - idx) as i32;
                        b.e.patch(
                            idx,
                            0x3700_0000
                                | ((bit >> 5) << 31)
                                | ((bit & 0x1f) << 19)
                                | (((delta as u32) & 0x3fff) << 5)
                                | reg,
                        );
                    }
                    MissBranch::Tbz { idx, reg, bit } => {
                        let delta = (stub_idx - idx) as i32;
                        b.e.patch(
                            idx,
                            0x3600_0000
                                | ((bit >> 5) << 31)
                                | ((bit & 0x1f) << 19)
                                | (((delta as u32) & 0x3fff) << 5)
                                | reg,
                        );
                    }
                }
            }
            b.e.mov_imm64(TMP0, miss.step_pc);
            b.e.str_u64(TMP0, REG_CTX, offset_of!(ThreadContext, pc));
            let payload =
                EXIT_MEM_MISS | (u64::from(miss.step_index) << 8) | (u64::from(len) << 16);
            b.e.mov_imm64(TMP0, payload);
            b.emit_b_abs(around.exit_addr);
        }
    }

    Translated { code: b.e.into_bytes(), links, places: b.places }
}
