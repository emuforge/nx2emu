//! IR values, arena references, and microinstructions
//! (ported from upstream `frontend/ir/value.{h,cpp}` and `microinstruction.cpp`).

use crate::exception::{throw_invalid_argument, throw_logic_error};
use crate::frontend::ir::attribute::Attribute;
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::modifiers::{FpControl, TextureInstInfo};
use crate::frontend::ir::opcodes::{Opcode, num_args_of, type_of};
use crate::frontend::ir::patch::Patch;
use crate::frontend::ir::pred::Pred;
use crate::frontend::ir::reg::Reg;
use crate::frontend::ir::ty::Type;

/// Arena handle referencing an [`Inst`] in [`IrArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstRef(pub u32);

/// Arena handle referencing a [`crate::frontend::ir::basic_block::Block`] in [`IrArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockRef(pub u32);

/// Typed value aliases matching upstream `TypedValue<T>` naming for 1:1 readability.
pub type U1 = Value;
pub type U8 = Value;
pub type U16 = Value;
pub type U32 = Value;
pub type U64 = Value;
pub type F16 = Value;
pub type F32 = Value;
pub type F64 = Value;
pub type U32U64 = Value;
pub type F32F64 = Value;
pub type U8U16U32U64 = Value;
pub type U16U32U64 = Value;
pub type F16F32F64 = Value;
pub type UAny = Value;

/// SSA value: either an immediate constant, metadata token, or a reference to an [`Inst`].
#[derive(Debug, Clone, Copy, Default)]
pub enum Value {
    #[default]
    Void,
    Inst(InstRef),
    Reg(Reg),
    Pred(Pred),
    Attribute(Attribute),
    Patch(Patch),
    U1(bool),
    U8(u8),
    U16(u16),
    U32(u32),
    F32(f32),
    U64(u64),
    F64(f64),
}

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::Void, Self::Void) => true,
            (Self::Inst(a), Self::Inst(b)) => a == b,
            (Self::Reg(a), Self::Reg(b)) => a == b,
            (Self::Pred(a), Self::Pred(b)) => a == b,
            (Self::Attribute(a), Self::Attribute(b)) => a == b,
            (Self::Patch(a), Self::Patch(b)) => a == b,
            (Self::U1(a), Self::U1(b)) => a == b,
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::U16(a), Self::U16(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => a.to_bits() == b.to_bits(),
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::F64(a), Self::F64(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }
}

impl Eq for Value {}

impl Value {
    #[must_use]
    pub const fn is_empty(self) -> bool {
        matches!(self, Self::Void)
    }

    #[must_use]
    pub const fn is_inst(self) -> bool {
        matches!(self, Self::Inst(_))
    }

    /// Returns true if this value is not directly an instruction reference (does not chase Identity).
    #[must_use]
    pub const fn is_immediate_direct(self) -> bool {
        !matches!(self, Self::Inst(_))
    }

    /// Returns true if this value is an `Opcode::Identity` instruction.
    #[must_use]
    pub fn is_identity(self, arena: &IrArena) -> bool {
        match self {
            Self::Inst(r) => arena.inst(r).op == Opcode::Identity,
            _ => false,
        }
    }

    /// Returns true if this value is an `Opcode::Phi` instruction.
    #[must_use]
    pub fn is_phi(self, arena: &IrArena) -> bool {
        match self {
            Self::Inst(r) => arena.inst(r).op == Opcode::Phi,
            _ => false,
        }
    }

    /// Returns true if this value resolves (following `Identity` chains) to an immediate or Void.
    #[must_use]
    pub fn is_immediate(self, arena: &IrArena) -> bool {
        let mut cur = self;
        while let Self::Inst(r) = cur {
            let inst = arena.inst(r);
            if inst.op == Opcode::Identity {
                cur = inst.args[0];
            } else {
                return false;
            }
        }
        true
    }

    /// Returns the instruction reference, panicking if `self` is not `Value::Inst`.
    #[must_use]
    pub fn inst(self) -> InstRef {
        match self {
            Self::Inst(r) => r,
            other => throw_logic_error(format!("Value::inst called on non-inst {other:?}")),
        }
    }

    #[must_use]
    pub const fn try_inst(self) -> Option<InstRef> {
        match self {
            Self::Inst(r) => Some(r),
            _ => None,
        }
    }

    /// Follows `Identity` chains and returns the underlying [`InstRef`].
    #[must_use]
    pub fn inst_recursive(self, arena: &IrArena) -> InstRef {
        let mut cur = self;
        loop {
            match cur {
                Self::Inst(r) => {
                    let inst = arena.inst(r);
                    if inst.op == Opcode::Identity {
                        cur = inst.args[0];
                    } else {
                        return r;
                    }
                }
                other => {
                    throw_logic_error(format!("Value::inst_recursive reached non-inst {other:?}"))
                }
            }
        }
    }

    /// Follows `Identity` chains and returns `Some(InstRef)` if it ends at an instruction.
    #[must_use]
    pub fn try_inst_recursive(self, arena: &IrArena) -> Option<InstRef> {
        let mut cur = self;
        while let Self::Inst(r) = cur {
            let inst = arena.inst(r);
            if inst.op == Opcode::Identity {
                cur = inst.args[0];
            } else {
                return Some(r);
            }
        }
        None
    }

    /// Follows `Identity` chains and returns the resolved [`Value`].
    #[must_use]
    pub fn resolve(self, arena: &IrArena) -> Self {
        let mut cur = self;
        while let Self::Inst(r) = cur {
            let inst = arena.inst(r);
            if inst.op == Opcode::Identity {
                cur = inst.args[0];
            } else {
                return cur;
            }
        }
        cur
    }

    /// Returns the IR [`Type`] of this value, chasing `Identity` and inspecting `Phi` flags.
    #[must_use]
    pub fn ty(self, arena: &IrArena) -> Type {
        match self.resolve(arena) {
            Self::Void => Type::VOID,
            Self::Inst(r) => arena.inst(r).ty(),
            Self::Reg(_) => Type::REG,
            Self::Pred(_) => Type::PRED,
            Self::Attribute(_) => Type::ATTRIBUTE,
            Self::Patch(_) => Type::PATCH,
            Self::U1(_) => Type::U1,
            Self::U8(_) => Type::U8,
            Self::U16(_) => Type::U16,
            Self::U32(_) => Type::U32,
            Self::F32(_) => Type::F32,
            Self::U64(_) => Type::U64,
            Self::F64(_) => Type::F64,
        }
    }

    #[must_use]
    pub fn reg(self) -> Reg {
        match self {
            Self::Reg(r) => r,
            other => throw_logic_error(format!("Expected Value::Reg, got {other:?}")),
        }
    }

    #[must_use]
    pub fn pred(self) -> Pred {
        match self {
            Self::Pred(p) => p,
            other => throw_logic_error(format!("Expected Value::Pred, got {other:?}")),
        }
    }

    #[must_use]
    pub fn attribute(self) -> Attribute {
        match self {
            Self::Attribute(a) => a,
            other => throw_logic_error(format!("Expected Value::Attribute, got {other:?}")),
        }
    }

    #[must_use]
    pub fn patch(self) -> Patch {
        match self {
            Self::Patch(p) => p,
            other => throw_logic_error(format!("Expected Value::Patch, got {other:?}")),
        }
    }

    #[must_use]
    pub fn u1(self, arena: &IrArena) -> bool {
        match self.resolve(arena) {
            Self::U1(v) => v,
            other => throw_logic_error(format!("Expected Value::U1, got {other:?}")),
        }
    }

    #[must_use]
    pub fn u8(self, arena: &IrArena) -> u8 {
        match self.resolve(arena) {
            Self::U8(v) => v,
            other => throw_logic_error(format!("Expected Value::U8, got {other:?}")),
        }
    }

    #[must_use]
    pub fn u16(self, arena: &IrArena) -> u16 {
        match self.resolve(arena) {
            Self::U16(v) => v,
            other => throw_logic_error(format!("Expected Value::U16, got {other:?}")),
        }
    }

    #[must_use]
    pub fn u32(self, arena: &IrArena) -> u32 {
        match self.resolve(arena) {
            Self::U32(v) => v,
            other => throw_logic_error(format!("Expected Value::U32, got {other:?}")),
        }
    }

    #[must_use]
    pub fn f32(self, arena: &IrArena) -> f32 {
        match self.resolve(arena) {
            Self::F32(v) => v,
            other => throw_logic_error(format!("Expected Value::F32, got {other:?}")),
        }
    }

    #[must_use]
    pub fn u64(self, arena: &IrArena) -> u64 {
        match self.resolve(arena) {
            Self::U64(v) => v,
            other => throw_logic_error(format!("Expected Value::U64, got {other:?}")),
        }
    }

    #[must_use]
    pub fn f64(self, arena: &IrArena) -> f64 {
        match self.resolve(arena) {
            Self::F64(v) => v,
            other => throw_logic_error(format!("Expected Value::F64, got {other:?}")),
        }
    }
}

/// Pseudo-operations attached to a parent instruction (carry/zero/sign/overflow/sparse/in-bounds).
#[derive(Debug, Clone, Default)]
pub struct AssociatedInsts {
    /// Shared slot for `GetZeroFromOp`, `GetSparseFromOp`, or `GetInBoundsFromOp`.
    pub zero_or_sparse_or_in_bounds: Option<InstRef>,
    pub sign_inst: Option<InstRef>,
    pub carry_inst: Option<InstRef>,
    pub overflow_inst: Option<InstRef>,
}

/// SSA microinstruction allocated inside [`IrArena`].
#[derive(Debug, Clone)]
pub struct Inst {
    pub op: Opcode,
    pub use_count: i32,
    pub flags: u32,
    pub definition: u32,
    pub args: [Value; 5],
    pub phi_args: Vec<(BlockRef, Value)>,
    pub associated_insts: Option<Box<AssociatedInsts>>,
    pub prev: Option<InstRef>,
    pub next: Option<InstRef>,
    pub parent_block: Option<BlockRef>,
}

impl Inst {
    #[must_use]
    pub fn new(op: Opcode, flags: u32) -> Self {
        Self {
            op,
            use_count: 0,
            flags,
            definition: 0,
            args: [Value::Void; 5],
            phi_args: Vec::new(),
            associated_insts: None,
            prev: None,
            next: None,
            parent_block: None,
        }
    }

    #[must_use]
    pub const fn opcode(&self) -> Opcode {
        self.op
    }

    #[must_use]
    pub const fn use_count(&self) -> i32 {
        self.use_count
    }

    #[must_use]
    pub const fn has_uses(&self) -> bool {
        self.use_count > 0
    }

    #[must_use]
    pub const fn is_phi(&self) -> bool {
        matches!(self.op, Opcode::Phi)
    }

    #[must_use]
    pub const fn has_associated_pseudo_operation(&self) -> bool {
        self.associated_insts.is_some()
    }

    #[must_use]
    pub const fn ty(&self) -> Type {
        if matches!(self.op, Opcode::Phi) { Type(self.flags) } else { type_of(self.op) }
    }

    #[must_use]
    pub fn num_args(&self) -> usize {
        if self.op == Opcode::Phi { self.phi_args.len() } else { num_args_of(self.op) }
    }

    #[must_use]
    pub fn arg(&self, index: usize) -> Value {
        if self.op == Opcode::Phi { self.phi_args[index].1 } else { self.args[index] }
    }

    #[must_use]
    pub fn phi_block(&self, index: usize) -> BlockRef {
        if self.op != Opcode::Phi {
            throw_logic_error(format!("{} is not a Phi instruction", self.op));
        }
        if index >= self.phi_args.len() {
            throw_invalid_argument(format!(
                "Out of bounds argument index {index} in phi instruction"
            ));
        }
        self.phi_args[index].0
    }

    #[must_use]
    pub const fn flags_raw(&self) -> u32 {
        self.flags
    }

    pub fn set_flags_raw(&mut self, value: u32) {
        self.flags = value;
    }

    #[must_use]
    pub const fn fp_control(&self) -> FpControl {
        FpControl::from_raw(self.flags)
    }

    pub fn set_fp_control(&mut self, control: FpControl) {
        self.flags = control.to_raw();
    }

    #[must_use]
    pub const fn texture_inst_info(&self) -> TextureInstInfo {
        TextureInstInfo::from_raw(self.flags)
    }

    pub fn set_texture_inst_info(&mut self, info: TextureInstInfo) {
        self.flags = info.raw;
    }

    #[must_use]
    pub const fn coherent(&self) -> bool {
        (self.flags & 1) != 0
    }

    pub fn set_coherent(&mut self, coherent: bool) {
        self.flags = u32::from(coherent);
    }

    #[must_use]
    pub const fn phi_type(&self) -> Type {
        Type(self.flags)
    }

    pub fn set_phi_type(&mut self, ty: Type) {
        self.flags = ty.0;
    }

    #[must_use]
    pub const fn definition(&self) -> u32 {
        self.definition
    }

    pub fn set_definition(&mut self, def: u32) {
        self.definition = def;
    }

    pub fn destructive_remove_usage(&mut self) {
        self.use_count -= 1;
    }

    pub fn destructive_add_usage(&mut self, count: i32) {
        self.use_count += count;
    }

    /// Returns true if this instruction must be kept even when its result has zero uses.
    #[must_use]
    pub const fn may_have_side_effects(&self) -> bool {
        matches!(
            self.op,
            Opcode::ConditionRef
                | Opcode::Reference
                | Opcode::PhiMove
                | Opcode::Prologue
                | Opcode::Epilogue
                | Opcode::Join
                | Opcode::DemoteToHelperInvocation
                | Opcode::Barrier
                | Opcode::WorkgroupMemoryBarrier
                | Opcode::DeviceMemoryBarrier
                | Opcode::WarpSharedMemoryBarrier
                | Opcode::BarrierVoteInit
                | Opcode::BarrierVote
                | Opcode::VotedBarrier
                | Opcode::EmitVertex
                | Opcode::EndPrimitive
                | Opcode::SetAttribute
                | Opcode::SetAttributeIndexed
                | Opcode::SetPatch
                | Opcode::IsbeWriteAttribute
                | Opcode::IsbeWriteMapU8
                | Opcode::IsbeWriteMapU32
                | Opcode::SetFragColor
                | Opcode::SetSampleMask
                | Opcode::SetFragDepth
                | Opcode::WriteGlobalU8
                | Opcode::WriteGlobalS8
                | Opcode::WriteGlobalU16
                | Opcode::WriteGlobalS16
                | Opcode::WriteGlobal32
                | Opcode::WriteGlobal64
                | Opcode::WriteGlobal128
                | Opcode::WriteStorageU8
                | Opcode::WriteStorageS8
                | Opcode::WriteStorageU16
                | Opcode::WriteStorageS16
                | Opcode::WriteStorage32
                | Opcode::WriteStorage64
                | Opcode::WriteStorage128
                | Opcode::WriteLocal
                | Opcode::WriteSharedU8
                | Opcode::WriteSharedU16
                | Opcode::WriteSharedU32
                | Opcode::WriteSharedU64
                | Opcode::WriteSharedU128
                | Opcode::SharedAtomicIAdd32
                | Opcode::SharedAtomicSMin32
                | Opcode::SharedAtomicUMin32
                | Opcode::SharedAtomicSMax32
                | Opcode::SharedAtomicUMax32
                | Opcode::SharedAtomicInc32
                | Opcode::SharedAtomicDec32
                | Opcode::SharedAtomicAnd32
                | Opcode::SharedAtomicOr32
                | Opcode::SharedAtomicXor32
                | Opcode::SharedAtomicExchange32
                | Opcode::SharedAtomicCompareExchange32
                | Opcode::SharedAtomicExchange64
                | Opcode::SharedAtomicExchange32x2
                | Opcode::GlobalAtomicIAdd32
                | Opcode::GlobalAtomicSMin32
                | Opcode::GlobalAtomicUMin32
                | Opcode::GlobalAtomicSMax32
                | Opcode::GlobalAtomicUMax32
                | Opcode::GlobalAtomicInc32
                | Opcode::GlobalAtomicDec32
                | Opcode::GlobalAtomicAnd32
                | Opcode::GlobalAtomicOr32
                | Opcode::GlobalAtomicXor32
                | Opcode::GlobalAtomicExchange32
                | Opcode::GlobalAtomicCompareExchange32
                | Opcode::GlobalAtomicIAdd64
                | Opcode::GlobalAtomicSMin64
                | Opcode::GlobalAtomicUMin64
                | Opcode::GlobalAtomicSMax64
                | Opcode::GlobalAtomicUMax64
                | Opcode::GlobalAtomicAnd64
                | Opcode::GlobalAtomicOr64
                | Opcode::GlobalAtomicXor64
                | Opcode::GlobalAtomicExchange64
                | Opcode::GlobalAtomicIAdd32x2
                | Opcode::GlobalAtomicSMin32x2
                | Opcode::GlobalAtomicUMin32x2
                | Opcode::GlobalAtomicSMax32x2
                | Opcode::GlobalAtomicUMax32x2
                | Opcode::GlobalAtomicAnd32x2
                | Opcode::GlobalAtomicOr32x2
                | Opcode::GlobalAtomicXor32x2
                | Opcode::GlobalAtomicExchange32x2
                | Opcode::GlobalAtomicAddF32
                | Opcode::GlobalAtomicAddF16x2
                | Opcode::GlobalAtomicAddF32x2
                | Opcode::GlobalAtomicMinF16x2
                | Opcode::GlobalAtomicMinF32x2
                | Opcode::GlobalAtomicMaxF16x2
                | Opcode::GlobalAtomicMaxF32x2
                | Opcode::StorageAtomicIAdd32
                | Opcode::StorageAtomicSMin32
                | Opcode::StorageAtomicUMin32
                | Opcode::StorageAtomicSMax32
                | Opcode::StorageAtomicUMax32
                | Opcode::StorageAtomicInc32
                | Opcode::StorageAtomicDec32
                | Opcode::StorageAtomicAnd32
                | Opcode::StorageAtomicOr32
                | Opcode::StorageAtomicXor32
                | Opcode::StorageAtomicExchange32
                | Opcode::StorageAtomicCompareExchange32
                | Opcode::StorageAtomicIAdd64
                | Opcode::StorageAtomicSMin64
                | Opcode::StorageAtomicUMin64
                | Opcode::StorageAtomicSMax64
                | Opcode::StorageAtomicUMax64
                | Opcode::StorageAtomicAnd64
                | Opcode::StorageAtomicOr64
                | Opcode::StorageAtomicXor64
                | Opcode::StorageAtomicExchange64
                | Opcode::StorageAtomicIAdd32x2
                | Opcode::StorageAtomicSMin32x2
                | Opcode::StorageAtomicUMin32x2
                | Opcode::StorageAtomicSMax32x2
                | Opcode::StorageAtomicUMax32x2
                | Opcode::StorageAtomicAnd32x2
                | Opcode::StorageAtomicOr32x2
                | Opcode::StorageAtomicXor32x2
                | Opcode::StorageAtomicExchange32x2
                | Opcode::StorageAtomicAddF32
                | Opcode::StorageAtomicAddF16x2
                | Opcode::StorageAtomicAddF32x2
                | Opcode::StorageAtomicMinF16x2
                | Opcode::StorageAtomicMinF32x2
                | Opcode::StorageAtomicMaxF16x2
                | Opcode::StorageAtomicMaxF32x2
                | Opcode::BindlessImageWrite
                | Opcode::BoundImageWrite
                | Opcode::ImageWrite
                | Opcode::BindlessImageAtomicIAdd32
                | Opcode::BindlessImageAtomicSMin32
                | Opcode::BindlessImageAtomicUMin32
                | Opcode::BindlessImageAtomicSMax32
                | Opcode::BindlessImageAtomicUMax32
                | Opcode::BindlessImageAtomicInc32
                | Opcode::BindlessImageAtomicDec32
                | Opcode::BindlessImageAtomicAnd32
                | Opcode::BindlessImageAtomicOr32
                | Opcode::BindlessImageAtomicXor32
                | Opcode::BindlessImageAtomicExchange32
                | Opcode::BoundImageAtomicIAdd32
                | Opcode::BoundImageAtomicSMin32
                | Opcode::BoundImageAtomicUMin32
                | Opcode::BoundImageAtomicSMax32
                | Opcode::BoundImageAtomicUMax32
                | Opcode::BoundImageAtomicInc32
                | Opcode::BoundImageAtomicDec32
                | Opcode::BoundImageAtomicAnd32
                | Opcode::BoundImageAtomicOr32
                | Opcode::BoundImageAtomicXor32
                | Opcode::BoundImageAtomicExchange32
                | Opcode::ImageAtomicIAdd32
                | Opcode::ImageAtomicSMin32
                | Opcode::ImageAtomicUMin32
                | Opcode::ImageAtomicSMax32
                | Opcode::ImageAtomicUMax32
                | Opcode::ImageAtomicInc32
                | Opcode::ImageAtomicDec32
                | Opcode::ImageAtomicAnd32
                | Opcode::ImageAtomicOr32
                | Opcode::ImageAtomicXor32
                | Opcode::ImageAtomicExchange32
        )
    }

    /// Returns true if this instruction is a pseudo-operation attached to its parent op.
    #[must_use]
    pub const fn is_pseudo_instruction(&self) -> bool {
        matches!(
            self.op,
            Opcode::GetZeroFromOp
                | Opcode::GetSignFromOp
                | Opcode::GetCarryFromOp
                | Opcode::GetOverflowFromOp
                | Opcode::GetSparseFromOp
                | Opcode::GetInBoundsFromOp
        )
    }
}
