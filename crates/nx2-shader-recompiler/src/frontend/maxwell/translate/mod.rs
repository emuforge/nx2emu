//! Maxwell SASS instruction translator dispatcher and visitor core.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/translate.{h,cpp}`
//! and `translate/impl/impl.{h,cpp}`.

pub mod common_encoding;
pub mod common_funcs;
pub mod half_floating_point_helper;
pub mod load_constant_encoding;
pub mod video_helper;

pub mod fp_ops;
pub mod int_ops;
pub mod mem_attr_ops;
pub mod tex_surf_ops;

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{BlockRef, F32, F64, IREmitter, IrArena, Reg, U1, U32, U64, Value};
use crate::frontend::maxwell::decode::decode;
use crate::frontend::maxwell::location::Location;
use crate::frontend::maxwell::opcodes::Opcode;

/// Extracts `len` unsigned bits starting at bit position `pos` from `raw`.
#[inline]
pub const fn bits(raw: u64, pos: u32, len: u32) -> u64 {
    if len == 64 { raw >> pos } else { (raw >> pos) & ((1u64 << len) - 1) }
}

/// Extracts `len` sign-extended bits starting at bit position `pos` from `raw`.
#[inline]
pub const fn sbits(raw: u64, pos: u32, len: u32) -> i64 {
    let shift = 64 - len;
    ((raw >> pos) << shift) as i64 >> shift
}

/// Extracts a single bit at `pos` as a boolean.
#[inline]
pub const fn bit(raw: u64, pos: u32) -> bool {
    ((raw >> pos) & 1) != 0
}

/// Integer comparison operation decoded from Maxwell comparison instructions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum CompareOp {
    False = 0,
    LessThan = 1,
    Equal = 2,
    LessThanEqual = 3,
    GreaterThan = 4,
    NotEqual = 5,
    GreaterThanEqual = 6,
    True = 7,
}

impl CompareOp {
    /// Decodes a 3-bit integer comparison code.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 7 {
            0 => Self::False,
            1 => Self::LessThan,
            2 => Self::Equal,
            3 => Self::LessThanEqual,
            4 => Self::GreaterThan,
            5 => Self::NotEqual,
            6 => Self::GreaterThanEqual,
            _ => Self::True,
        }
    }
}

/// Boolean combine operator for predicate instructions (`AND`, `OR`, `XOR`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum BooleanOp {
    AND = 0,
    OR = 1,
    XOR = 2,
}

impl BooleanOp {
    /// Decodes a 2-bit boolean combine operator (panics on invalid value 3).
    #[inline]
    pub fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::AND,
            1 => Self::OR,
            2 => Self::XOR,
            other => throw_not_implemented(format!("Invalid bop {other}")),
        }
    }
}

/// Predicate test mode on an integer operation result.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum PredicateOp {
    False = 0,
    True = 1,
    Zero = 2,
    NonZero = 3,
}

impl PredicateOp {
    /// Decodes a 2-bit predicate op.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::False,
            1 => Self::True,
            2 => Self::Zero,
            _ => Self::NonZero,
        }
    }
}

/// Floating-point comparison operator decoded from Maxwell FP comparison instructions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum FPCompareOp {
    F = 0,
    LT = 1,
    EQ = 2,
    LE = 3,
    GT = 4,
    NE = 5,
    GE = 6,
    NUM = 7,
    Nan = 8,
    LTU = 9,
    EQU = 10,
    LEU = 11,
    GTU = 12,
    NEU = 13,
    GEU = 14,
    T = 15,
}

impl FPCompareOp {
    /// Decodes a 4-bit floating-point comparison code.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 15 {
            0 => Self::F,
            1 => Self::LT,
            2 => Self::EQ,
            3 => Self::LE,
            4 => Self::GT,
            5 => Self::NE,
            6 => Self::GE,
            7 => Self::NUM,
            8 => Self::Nan,
            9 => Self::LTU,
            10 => Self::EQU,
            11 => Self::LEU,
            12 => Self::GTU,
            13 => Self::NEU,
            14 => Self::GEU,
            _ => Self::T,
        }
    }
}

fn cbuf_addr(insn: u64) -> (u32, u32) {
    let offset = bits(insn, 20, 14);
    let binding = bits(insn, 34, 5);
    if binding >= 18 {
        throw_not_implemented(format!("Out of bounds constant buffer binding {binding}"));
    }
    if offset >= 0x10_000 {
        throw_not_implemented(format!("Out of bounds constant buffer offset {offset}"));
    }
    (binding as u32, (offset as u32) * 4)
}

fn cbuf_lower_bits(ir: &mut IREmitter<'_>, unaligned: bool, binding: U32, offset: u32) -> U32 {
    if unaligned { ir.imm32(0) } else { ir.get_cbuf(binding, Value::U32(offset)) }
}

/// Instruction translator visitor holding the active environment and IR emitter.
pub struct TranslatorVisitor<'a, 'b, E: Environment + ?Sized> {
    pub env: &'a mut E,
    pub ir: IREmitter<'b>,
}

impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    /// Creates a new visitor emitting instructions into `block`.
    pub fn new(env: &'a mut E, arena: &'b mut IrArena, block: BlockRef) -> Self {
        Self { env, ir: IREmitter::new(arena, block) }
    }

    /// Reads 32-bit integer register `reg`.
    #[inline]
    pub fn x(&mut self, reg: Reg) -> U32 {
        self.ir.get_reg(reg)
    }

    /// Reads aligned 64-bit integer register pair `(reg, reg + 1)`.
    pub fn l(&mut self, reg: Reg) -> U64 {
        if !reg.is_aligned(2) {
            throw_not_implemented(format!("Unaligned source register {reg}"));
        }
        let lo = self.x(reg);
        let hi = self.x(reg.offset(1));
        let vec = self.ir.composite_construct_2(lo, hi);
        self.ir.pack_uint_2x32(vec)
    }

    /// Reads 32-bit float register `reg`.
    #[inline]
    pub fn f(&mut self, reg: Reg) -> F32 {
        let v = self.x(reg);
        self.ir.bit_cast_f32_u32(v)
    }

    /// Reads aligned 64-bit double register pair `(reg, reg + 1)`.
    pub fn d(&mut self, reg: Reg) -> F64 {
        if !reg.is_aligned(2) {
            throw_not_implemented(format!("Unaligned source register {reg}"));
        }
        let lo = self.x(reg);
        let hi = self.x(reg.offset(1));
        let vec = self.ir.composite_construct_2(lo, hi);
        self.ir.pack_double_2x32(vec)
    }

    /// Writes 32-bit integer `value` to `dest_reg`.
    #[inline]
    pub fn set_x(&mut self, dest_reg: Reg, value: U32) {
        self.ir.set_reg(dest_reg, value);
    }

    /// Writes 64-bit integer `value` to aligned register pair `(dest_reg, dest_reg + 1)`.
    pub fn set_l(&mut self, dest_reg: Reg, value: U64) {
        if !dest_reg.is_aligned(2) {
            throw_not_implemented(format!("Unaligned destination register {dest_reg}"));
        }
        let result = self.ir.unpack_uint_2x32(value);
        for i in 0..2 {
            let elem = self.ir.composite_extract(result, i);
            self.set_x(dest_reg.offset(i as i32), elem);
        }
    }

    /// Writes 32-bit float `value` to `dest_reg`.
    #[inline]
    pub fn set_f(&mut self, dest_reg: Reg, value: F32) {
        let bits_u32 = self.ir.bit_cast_u32_f32(value);
        self.set_x(dest_reg, bits_u32);
    }

    /// Writes 64-bit double `value` to aligned register pair `(dest_reg, dest_reg + 1)`.
    pub fn set_d(&mut self, dest_reg: Reg, value: F64) {
        if !dest_reg.is_aligned(2) {
            throw_not_implemented(format!("Unaligned destination register {dest_reg}"));
        }
        let result = self.ir.unpack_double_2x32(value);
        for i in 0..2 {
            let elem = self.ir.composite_extract(result, i);
            self.set_x(dest_reg.offset(i as i32), elem);
        }
    }

    #[inline]
    pub fn get_reg8(&mut self, insn: u64) -> U32 {
        self.x(Reg::from_u32(bits(insn, 8, 8) as u32))
    }

    #[inline]
    pub fn get_reg20(&mut self, insn: u64) -> U32 {
        self.x(Reg::from_u32(bits(insn, 20, 8) as u32))
    }

    #[inline]
    pub fn get_reg39(&mut self, insn: u64) -> U32 {
        self.x(Reg::from_u32(bits(insn, 39, 8) as u32))
    }

    #[inline]
    pub fn get_float_reg8(&mut self, insn: u64) -> F32 {
        let v = self.get_reg8(insn);
        self.ir.bit_cast_f32_u32(v)
    }

    #[inline]
    pub fn get_float_reg20(&mut self, insn: u64) -> F32 {
        let v = self.get_reg20(insn);
        self.ir.bit_cast_f32_u32(v)
    }

    #[inline]
    pub fn get_float_reg39(&mut self, insn: u64) -> F32 {
        let v = self.get_reg39(insn);
        self.ir.bit_cast_f32_u32(v)
    }

    #[inline]
    pub fn get_double_reg20(&mut self, insn: u64) -> F64 {
        self.d(Reg::from_u32(bits(insn, 20, 8) as u32))
    }

    #[inline]
    pub fn get_double_reg39(&mut self, insn: u64) -> F64 {
        self.d(Reg::from_u32(bits(insn, 39, 8) as u32))
    }

    #[inline]
    pub fn get_cbuf(&mut self, insn: u64) -> U32 {
        let (binding, byte_offset) = cbuf_addr(insn);
        self.ir.get_cbuf(Value::U32(binding), Value::U32(byte_offset))
    }

    #[inline]
    pub fn get_float_cbuf(&mut self, insn: u64) -> F32 {
        let (binding, byte_offset) = cbuf_addr(insn);
        self.ir.get_float_cbuf(Value::U32(binding), Value::U32(byte_offset))
    }

    pub fn get_double_cbuf(&mut self, insn: u64) -> F64 {
        let unaligned = bit(insn, 20);
        let (binding, offset) = cbuf_addr(insn);
        let addr = if unaligned { offset | 4 } else { (offset & !7) | 4 };
        let binding_val = Value::U32(binding);
        let value = self.ir.get_cbuf(binding_val, Value::U32(addr));
        let lower_bits = cbuf_lower_bits(&mut self.ir, unaligned, binding_val, offset);
        let vec = self.ir.composite_construct_2(lower_bits, value);
        self.ir.pack_double_2x32(vec)
    }

    pub fn get_packed_cbuf(&mut self, insn: u64) -> U64 {
        if bit(insn, 20) {
            throw_not_implemented("Unaligned packed constant buffer read");
        }
        let (binding, lower_offset) = cbuf_addr(insn);
        let binding_val = Value::U32(binding);
        let upper_offset = self.ir.imm32(lower_offset + 4);
        let lower_value = self.ir.get_cbuf(binding_val, Value::U32(lower_offset));
        let upper_value = self.ir.get_cbuf(binding_val, upper_offset);
        let vec = self.ir.composite_construct_2(lower_value, upper_value);
        self.ir.pack_uint_2x32(vec)
    }

    #[inline]
    fn get_imm20_u32(insn: u64) -> u32 {
        let val = bits(insn, 20, 19);
        if bit(insn, 56) {
            let raw = val as i64;
            (-(1i64 << 19) + raw) as i32 as u32
        } else {
            val as u32
        }
    }

    #[inline]
    pub fn get_imm20(&mut self, insn: u64) -> U32 {
        self.ir.imm32(Self::get_imm20_u32(insn))
    }

    #[inline]
    pub fn get_float_imm20(&mut self, insn: u64) -> F32 {
        let sign_bit = if bit(insn, 56) { 1u32 << 31 } else { 0 };
        let value = (bits(insn, 20, 19) as u32) << 12;
        self.ir.imm32_f32(f32::from_bits(value | sign_bit))
    }

    #[inline]
    pub fn get_double_imm20(&mut self, insn: u64) -> F64 {
        let sign_bit = if bit(insn, 56) { 1u64 << 63 } else { 0 };
        let value = bits(insn, 20, 19) << 44;
        self.ir.imm64_f64(f64::from_bits(value | sign_bit))
    }

    #[inline]
    pub fn get_packed_imm20(&mut self, insn: u64) -> U64 {
        let value = Self::get_imm20_u32(insn) as u64;
        self.ir.imm64(value << 32)
    }

    #[inline]
    pub fn get_imm32(&mut self, insn: u64) -> U32 {
        self.ir.imm32(bits(insn, 20, 32) as u32)
    }

    #[inline]
    pub fn get_float_imm32(&mut self, insn: u64) -> F32 {
        self.ir.imm32_f32(f32::from_bits(bits(insn, 20, 32) as u32))
    }

    #[inline]
    pub fn set_z_flag(&mut self, value: U1) {
        self.ir.set_z_flag(value);
    }

    #[inline]
    pub fn set_s_flag(&mut self, value: U1) {
        self.ir.set_s_flag(value);
    }

    #[inline]
    pub fn set_c_flag(&mut self, value: U1) {
        self.ir.set_c_flag(value);
    }

    #[inline]
    pub fn set_o_flag(&mut self, value: U1) {
        self.ir.set_o_flag(value);
    }

    #[inline]
    pub fn reset_zero(&mut self) {
        let f = self.ir.imm1(false);
        self.set_z_flag(f);
    }

    #[inline]
    pub fn reset_s_flag(&mut self) {
        let f = self.ir.imm1(false);
        self.set_s_flag(f);
    }

    #[inline]
    pub fn reset_c_flag(&mut self) {
        let f = self.ir.imm1(false);
        self.set_c_flag(f);
    }

    #[inline]
    pub fn reset_o_flag(&mut self) {
        let f = self.ir.imm1(false);
        self.set_o_flag(f);
    }

    /// Dispatches a single decoded Maxwell instruction to its translator method.
    pub fn dispatch(&mut self, opcode: Opcode, insn: u64) {
        match opcode {
            Opcode::TENSOR_MUL_ADD => self.TENSOR_MUL_ADD(insn),
            Opcode::CCTLT => self.CCTLT(insn),
            Opcode::AL2P => self.AL2P(insn),
            Opcode::ALD => self.ALD(insn),
            Opcode::AST => self.AST(insn),
            Opcode::B2R => self.B2R(insn),
            Opcode::BAR => self.BAR(insn),
            Opcode::BFE_cbuf => self.BFE_cbuf(insn),
            Opcode::BFE_reg => self.BFE_reg(insn),
            Opcode::BFI_cr => self.BFI_cr(insn),
            Opcode::BFI_rc => self.BFI_rc(insn),
            Opcode::BFI_reg => self.BFI_reg(insn),
            Opcode::CS2R => self.CS2R(insn),
            Opcode::CSET => self.CSET(insn),
            Opcode::CSETP => self.CSETP(insn),
            Opcode::DADD_cbuf => self.DADD_cbuf(insn),
            Opcode::DADD_reg => self.DADD_reg(insn),
            Opcode::DEPBAR => self.DEPBAR(insn),
            Opcode::DMNMX_cbuf => self.DMNMX_cbuf(insn),
            Opcode::DMNMX_reg => self.DMNMX_reg(insn),
            Opcode::DMUL_cbuf => self.DMUL_cbuf(insn),
            Opcode::DMUL_reg => self.DMUL_reg(insn),
            Opcode::F2F_cbuf => self.F2F_cbuf(insn),
            Opcode::F2F_reg => self.F2F_reg(insn),
            Opcode::F2I_cbuf => self.F2I_cbuf(insn),
            Opcode::F2I_reg => self.F2I_reg(insn),
            Opcode::FADD_cbuf => self.FADD_cbuf(insn),
            Opcode::FADD_reg => self.FADD_reg(insn),
            Opcode::FCHK_cbuf => self.FCHK_cbuf(insn),
            Opcode::FCHK_reg => self.FCHK_reg(insn),
            Opcode::FLO_cbuf => self.FLO_cbuf(insn),
            Opcode::FLO_reg => self.FLO_reg(insn),
            Opcode::FMNMX_cbuf => self.FMNMX_cbuf(insn),
            Opcode::FMNMX_reg => self.FMNMX_reg(insn),
            Opcode::FMUL_cbuf => self.FMUL_cbuf(insn),
            Opcode::FMUL_reg => self.FMUL_reg(insn),
            Opcode::FSWZADD => self.FSWZADD(insn),
            Opcode::HADD2_reg => self.HADD2_reg(insn),
            Opcode::HFMA2_reg => self.HFMA2_reg(insn),
            Opcode::HMUL2_reg => self.HMUL2_reg(insn),
            Opcode::HSET2_reg => self.HSET2_reg(insn),
            Opcode::HSETP2_reg => self.HSETP2_reg(insn),
            Opcode::I2F_cbuf => self.I2F_cbuf(insn),
            Opcode::I2F_reg => self.I2F_reg(insn),
            Opcode::I2I_cbuf => self.I2I_cbuf(insn),
            Opcode::I2I_reg => self.I2I_reg(insn),
            Opcode::IADD_cbuf => self.IADD_cbuf(insn),
            Opcode::IADD_reg => self.IADD_reg(insn),
            Opcode::IDP_imm => self.IDP_imm(insn),
            Opcode::IDP_reg => self.IDP_reg(insn),
            Opcode::IMNMX_cbuf => self.IMNMX_cbuf(insn),
            Opcode::IMNMX_reg => self.IMNMX_reg(insn),
            Opcode::IMUL_cbuf => self.IMUL_cbuf(insn),
            Opcode::IMUL_reg => self.IMUL_reg(insn),
            Opcode::ISBERD => self.ISBERD(insn),
            Opcode::ISBE_nx2 => self.ISBE_nx2(insn),
            Opcode::ISCADD_cbuf => self.ISCADD_cbuf(insn),
            Opcode::ISCADD_reg => self.ISCADD_reg(insn),
            Opcode::LDC => self.LDC(insn),
            Opcode::LDG => self.LDG(insn),
            Opcode::LDL => self.LDL(insn),
            Opcode::LDS => self.LDS(insn),
            Opcode::LEA_hi_reg => self.LEA_hi_reg(insn),
            Opcode::LEA_lo_reg => self.LEA_lo_reg(insn),
            Opcode::LEPC => self.LEPC(insn),
            Opcode::LOP3_reg => self.LOP3_reg(insn),
            Opcode::LOP_cbuf => self.LOP_cbuf(insn),
            Opcode::LOP_reg => self.LOP_reg(insn),
            Opcode::MEMBAR => self.MEMBAR(insn),
            Opcode::MOV_cbuf => self.MOV_cbuf(insn),
            Opcode::MOV_reg => self.MOV_reg(insn),
            Opcode::MUFU => self.MUFU(insn),
            Opcode::NOP => self.NOP(insn),
            Opcode::OUT_cbuf => self.OUT_cbuf(insn),
            Opcode::OUT_reg => self.OUT_reg(insn),
            Opcode::P2R_cbuf => self.P2R_cbuf(insn),
            Opcode::P2R_imm => self.P2R_imm(insn),
            Opcode::P2R_reg => self.P2R_reg(insn),
            Opcode::PIXLD => self.PIXLD(insn),
            Opcode::POPC_cbuf => self.POPC_cbuf(insn),
            Opcode::POPC_reg => self.POPC_reg(insn),
            Opcode::PSET => self.PSET(insn),
            Opcode::PSETP => self.PSETP(insn),
            Opcode::R2B => self.R2B(insn),
            Opcode::R2P_cbuf => self.R2P_cbuf(insn),
            Opcode::R2P_reg => self.R2P_reg(insn),
            Opcode::RED => self.RED(insn),
            Opcode::RRO_cbuf => self.RRO_cbuf(insn),
            Opcode::RRO_reg => self.RRO_reg(insn),
            Opcode::S2R => self.S2R(insn),
            Opcode::SEL_cbuf => self.SEL_cbuf(insn),
            Opcode::SEL_reg => self.SEL_reg(insn),
            Opcode::SHFL => self.SHFL(insn),
            Opcode::SHF_l_reg => self.SHF_l_reg(insn),
            Opcode::SHF_r_reg => self.SHF_r_reg(insn),
            Opcode::SHL_cbuf => self.SHL_cbuf(insn),
            Opcode::SHL_reg => self.SHL_reg(insn),
            Opcode::SHR_cbuf => self.SHR_cbuf(insn),
            Opcode::SHR_reg => self.SHR_reg(insn),
            Opcode::STG => self.STG(insn),
            Opcode::STL => self.STL(insn),
            Opcode::STP => self.STP(insn),
            Opcode::STS => self.STS(insn),
            Opcode::SYNC => self.SYNC(insn),
            Opcode::TMML => self.TMML(insn),
            Opcode::TMML_b => self.TMML_b(insn),
            Opcode::TXA => self.TXA(insn),
            Opcode::TXQ => self.TXQ(insn),
            Opcode::TXQ_b => self.TXQ_b(insn),
            Opcode::VOTE => self.VOTE(insn),
            Opcode::VOTE_vtg => self.VOTE_vtg(insn),
            Opcode::VSETP => self.VSETP(insn),
            Opcode::ATOM_cas => self.ATOM_cas(insn),
            Opcode::BFE_imm => self.BFE_imm(insn),
            Opcode::BFI_imm => self.BFI_imm(insn),
            Opcode::BPT => self.BPT(insn),
            Opcode::BRA => self.BRA(insn),
            Opcode::BRK => self.BRK(insn),
            Opcode::BRX => self.BRX(insn),
            Opcode::CAL => self.CAL(insn),
            Opcode::CONT => self.CONT(insn),
            Opcode::DADD_imm => self.DADD_imm(insn),
            Opcode::DFMA_cr => self.DFMA_cr(insn),
            Opcode::DFMA_rc => self.DFMA_rc(insn),
            Opcode::DFMA_reg => self.DFMA_reg(insn),
            Opcode::DMNMX_imm => self.DMNMX_imm(insn),
            Opcode::DMUL_imm => self.DMUL_imm(insn),
            Opcode::DSETP_cbuf => self.DSETP_cbuf(insn),
            Opcode::DSETP_reg => self.DSETP_reg(insn),
            Opcode::EXIT => self.EXIT(insn),
            Opcode::F2F_imm => self.F2F_imm(insn),
            Opcode::F2I_imm => self.F2I_imm(insn),
            Opcode::FADD_imm => self.FADD_imm(insn),
            Opcode::FCHK_imm => self.FCHK_imm(insn),
            Opcode::FCMP_cr => self.FCMP_cr(insn),
            Opcode::FCMP_rc => self.FCMP_rc(insn),
            Opcode::FCMP_reg => self.FCMP_reg(insn),
            Opcode::FLO_imm => self.FLO_imm(insn),
            Opcode::FMNMX_imm => self.FMNMX_imm(insn),
            Opcode::FMUL_imm => self.FMUL_imm(insn),
            Opcode::FSETP_cbuf => self.FSETP_cbuf(insn),
            Opcode::FSETP_reg => self.FSETP_reg(insn),
            Opcode::GETCRSPTR => self.GETCRSPTR(insn),
            Opcode::GETLMEMBASE => self.GETLMEMBASE(insn),
            Opcode::I2F_imm => self.I2F_imm(insn),
            Opcode::I2I_imm => self.I2I_imm(insn),
            Opcode::IADD3_cbuf => self.IADD3_cbuf(insn),
            Opcode::IADD3_reg => self.IADD3_reg(insn),
            Opcode::IADD_imm => self.IADD_imm(insn),
            Opcode::ICMP_cr => self.ICMP_cr(insn),
            Opcode::ICMP_rc => self.ICMP_rc(insn),
            Opcode::ICMP_reg => self.ICMP_reg(insn),
            Opcode::IDE => self.IDE(insn),
            Opcode::IMNMX_imm => self.IMNMX_imm(insn),
            Opcode::IMUL_imm => self.IMUL_imm(insn),
            Opcode::ISCADD_imm => self.ISCADD_imm(insn),
            Opcode::ISETP_cbuf => self.ISETP_cbuf(insn),
            Opcode::ISETP_reg => self.ISETP_reg(insn),
            Opcode::ISET_cbuf => self.ISET_cbuf(insn),
            Opcode::ISET_reg => self.ISET_reg(insn),
            Opcode::JCAL => self.JCAL(insn),
            Opcode::JMP => self.JMP(insn),
            Opcode::JMX => self.JMX(insn),
            Opcode::KIL => self.KIL(insn),
            Opcode::LEA_lo_cbuf => self.LEA_lo_cbuf(insn),
            Opcode::LEA_lo_imm => self.LEA_lo_imm(insn),
            Opcode::LONGJMP => self.LONGJMP(insn),
            Opcode::LOP_imm => self.LOP_imm(insn),
            Opcode::MOV32I => self.MOV32I(insn),
            Opcode::MOV_imm => self.MOV_imm(insn),
            Opcode::OUT_imm => self.OUT_imm(insn),
            Opcode::PBK => self.PBK(insn),
            Opcode::PCNT => self.PCNT(insn),
            Opcode::PEXIT => self.PEXIT(insn),
            Opcode::PLONGJMP => self.PLONGJMP(insn),
            Opcode::POPC_imm => self.POPC_imm(insn),
            Opcode::PRET => self.PRET(insn),
            Opcode::PRMT_cr => self.PRMT_cr(insn),
            Opcode::PRMT_rc => self.PRMT_rc(insn),
            Opcode::PRMT_reg => self.PRMT_reg(insn),
            Opcode::R2P_imm => self.R2P_imm(insn),
            Opcode::RAM => self.RAM(insn),
            Opcode::RET => self.RET(insn),
            Opcode::RRO_imm => self.RRO_imm(insn),
            Opcode::RTT => self.RTT(insn),
            Opcode::SAM => self.SAM(insn),
            Opcode::SEL_imm => self.SEL_imm(insn),
            Opcode::SETCRSPTR => self.SETCRSPTR(insn),
            Opcode::SETLMEMBASE => self.SETLMEMBASE(insn),
            Opcode::SHF_l_imm => self.SHF_l_imm(insn),
            Opcode::SHF_r_imm => self.SHF_r_imm(insn),
            Opcode::SHL_imm => self.SHL_imm(insn),
            Opcode::SHR_imm => self.SHR_imm(insn),
            Opcode::SSY => self.SSY(insn),
            Opcode::CCTL => self.CCTL(insn),
            Opcode::CCTLL => self.CCTLL(insn),
            Opcode::DFMA_imm => self.DFMA_imm(insn),
            Opcode::DSETP_imm => self.DSETP_imm(insn),
            Opcode::FCMP_imm => self.FCMP_imm(insn),
            Opcode::FSETP_imm => self.FSETP_imm(insn),
            Opcode::IADD3_imm => self.IADD3_imm(insn),
            Opcode::ICMP_imm => self.ICMP_imm(insn),
            Opcode::ISETP_imm => self.ISETP_imm(insn),
            Opcode::ISET_imm => self.ISET_imm(insn),
            Opcode::PRMT_imm => self.PRMT_imm(insn),
            Opcode::SULD => self.SULD(insn),
            Opcode::SURED => self.SURED(insn),
            Opcode::SUST => self.SUST(insn),
            Opcode::TEX_b => self.TEX_b(insn),
            Opcode::TLD4_b => self.TLD4_b(insn),
            Opcode::TXD => self.TXD(insn),
            Opcode::TXD_b => self.TXD_b(insn),
            Opcode::XMAD_reg => self.XMAD_reg(insn),
            Opcode::DSET_cbuf => self.DSET_cbuf(insn),
            Opcode::DSET_reg => self.DSET_reg(insn),
            Opcode::FFMA_cr => self.FFMA_cr(insn),
            Opcode::FFMA_rc => self.FFMA_rc(insn),
            Opcode::FFMA_reg => self.FFMA_reg(insn),
            Opcode::IMADSP_cr => self.IMADSP_cr(insn),
            Opcode::IMADSP_rc => self.IMADSP_rc(insn),
            Opcode::IMADSP_reg => self.IMADSP_reg(insn),
            Opcode::IMAD_cr => self.IMAD_cr(insn),
            Opcode::IMAD_rc => self.IMAD_rc(insn),
            Opcode::IMAD_reg => self.IMAD_reg(insn),
            Opcode::SUATOM => self.SUATOM(insn),
            Opcode::SUATOM_cas => self.SUATOM_cas(insn),
            Opcode::TLD4S => self.TLD4S(insn),
            Opcode::VABSDIFF4 => self.VABSDIFF4(insn),
            Opcode::XMAD_imm => self.XMAD_imm(insn),
            Opcode::XMAD_rc => self.XMAD_rc(insn),
            Opcode::ATOM => self.ATOM(insn),
            Opcode::ATOMS => self.ATOMS(insn),
            Opcode::ATOMS_cas => self.ATOMS_cas(insn),
            Opcode::DSET_imm => self.DSET_imm(insn),
            Opcode::FFMA_imm => self.FFMA_imm(insn),
            Opcode::FMUL32I => self.FMUL32I(insn),
            Opcode::FSET_cbuf => self.FSET_cbuf(insn),
            Opcode::FSET_reg => self.FSET_reg(insn),
            Opcode::HADD2_cbuf => self.HADD2_cbuf(insn),
            Opcode::HADD2_imm => self.HADD2_imm(insn),
            Opcode::HMUL2_cbuf => self.HMUL2_cbuf(insn),
            Opcode::HMUL2_imm => self.HMUL2_imm(insn),
            Opcode::HSET2_cbuf => self.HSET2_cbuf(insn),
            Opcode::HSET2_imm => self.HSET2_imm(insn),
            Opcode::HSETP2_cbuf => self.HSETP2_cbuf(insn),
            Opcode::HSETP2_imm => self.HSETP2_imm(insn),
            Opcode::IMADSP_imm => self.IMADSP_imm(insn),
            Opcode::IMAD_imm => self.IMAD_imm(insn),
            Opcode::IMUL32I => self.IMUL32I(insn),
            Opcode::IPA => self.IPA(insn),
            Opcode::TLD => self.TLD(insn),
            Opcode::TLD_b => self.TLD_b(insn),
            Opcode::VABSDIFF => self.VABSDIFF(insn),
            Opcode::VMAD => self.VMAD(insn),
            Opcode::VSHL => self.VSHL(insn),
            Opcode::VSHR => self.VSHR(insn),
            Opcode::FSET_imm => self.FSET_imm(insn),
            Opcode::HADD2_32I => self.HADD2_32I(insn),
            Opcode::HFMA2_32I => self.HFMA2_32I(insn),
            Opcode::HMUL2_32I => self.HMUL2_32I(insn),
            Opcode::IADD32I => self.IADD32I(insn),
            Opcode::LOP3_cbuf => self.LOP3_cbuf(insn),
            Opcode::VMNMX => self.VMNMX(insn),
            Opcode::VSET => self.VSET(insn),
            Opcode::XMAD_cr => self.XMAD_cr(insn),
            Opcode::FADD32I => self.FADD32I(insn),
            Opcode::FFMA32I => self.FFMA32I(insn),
            Opcode::HFMA2_cr => self.HFMA2_cr(insn),
            Opcode::HFMA2_imm => self.HFMA2_imm(insn),
            Opcode::HFMA2_rc => self.HFMA2_rc(insn),
            Opcode::IMAD32I => self.IMAD32I(insn),
            Opcode::ISCADD32I => self.ISCADD32I(insn),
            Opcode::LEA_hi_cbuf => self.LEA_hi_cbuf(insn),
            Opcode::LOP32I => self.LOP32I(insn),
            Opcode::LOP3_imm => self.LOP3_imm(insn),
            Opcode::TEXS => self.TEXS(insn),
            Opcode::TLD4 => self.TLD4(insn),
            Opcode::TLDS => self.TLDS(insn),
            Opcode::VADD => self.VADD(insn),
            Opcode::TEX => self.TEX(insn),
            Opcode::LD => self.LD(insn),
            Opcode::ST => self.ST(insn),
        }
    }
}

/// Translates Maxwell SASS instructions in `[location_begin, location_end)` into IR inside `block`.
pub fn translate<E: Environment + ?Sized>(
    env: &mut E,
    arena: &mut IrArena,
    block: BlockRef,
    location_begin: u32,
    location_end: u32,
) {
    if location_begin == location_end {
        return;
    }
    let mut visitor = TranslatorVisitor::new(env, arena, block);
    let mut pc = Location::new(location_begin);
    let end = Location::new(location_end);
    while pc != end {
        let insn = visitor.env.read_instruction(pc.offset());
        let opcode = decode(insn);
        visitor.dispatch(opcode, insn);
        pc.step_in_place();
    }
}
