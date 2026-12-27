//! IR instruction builder (ported 1:1 from the upstream reference `frontend/ir/ir_emitter.{h,cpp}`).

use crate::exception::{throw_invalid_argument, throw_logic_error, throw_not_implemented};
use crate::frontend::ir::attribute::Attribute;
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::condition::Condition;
use crate::frontend::ir::flow_test::FlowTest;
use crate::frontend::ir::modifiers::{FpControl, TextureInstInfo};
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::patch::Patch;
use crate::frontend::ir::pred::Pred;
use crate::frontend::ir::reg::Reg;
use crate::frontend::ir::ty::Type;
use crate::frontend::ir::value::{
    BlockRef, F16F32F64, F32, F32F64, F64, InstRef, U1, U8, U8U16U32U64, U16, U32, U32U64, U64,
    Value,
};

fn throw_invalid_type(ty: Type) -> ! {
    throw_invalid_argument(format!("Invalid type {ty}"));
}

/// Safe IR emitter inserting instructions into a [`crate::frontend::ir::Block`] inside [`IrArena`].
pub struct IREmitter<'a> {
    pub arena: &'a mut IrArena,
    pub block: BlockRef,
    /// Insertion cursor: `Some(inst)` inserts immediately before `inst`; `None` appends at end.
    pub insertion_point: Option<InstRef>,
}

impl<'a> IREmitter<'a> {
    /// Creates an emitter appending at the end of `block`.
    pub fn new(arena: &'a mut IrArena, block: BlockRef) -> Self {
        Self { arena, block, insertion_point: None }
    }

    /// Creates an emitter inserting before `insertion_point` (`None` = end of block).
    pub fn at(arena: &'a mut IrArena, block: BlockRef, insertion_point: Option<InstRef>) -> Self {
        Self { arena, block, insertion_point }
    }

    /// Creates an emitter inserting at the very beginning of `block`.
    pub fn at_begin(arena: &'a mut IrArena, block: BlockRef) -> Self {
        let head = arena.block(block).head;
        Self { arena, block, insertion_point: head }
    }

    /// Low-level instruction emission helper without flags.
    pub fn emit(&mut self, op: Opcode, args: &[Value]) -> Value {
        let r = self.arena.prepend_new_inst(self.block, self.insertion_point, op, args, 0);
        Value::Inst(r)
    }

    /// Low-level instruction emission helper with raw `u32` flags.
    pub fn emit_flags(&mut self, op: Opcode, flags: u32, args: &[Value]) -> Value {
        let r = self.arena.prepend_new_inst(self.block, self.insertion_point, op, args, flags);
        Value::Inst(r)
    }

    // ---- Immediates ----

    #[must_use]
    pub const fn imm1(&self, value: bool) -> U1 {
        Value::U1(value)
    }
    #[must_use]
    pub const fn imm8(&self, value: u8) -> U8 {
        Value::U8(value)
    }
    #[must_use]
    pub const fn imm16(&self, value: u16) -> U16 {
        Value::U16(value)
    }
    #[must_use]
    pub const fn imm32(&self, value: u32) -> U32 {
        Value::U32(value)
    }
    #[must_use]
    pub const fn imm32_i32(&self, value: i32) -> U32 {
        Value::U32(value as u32)
    }
    #[must_use]
    pub const fn imm32_f32(&self, value: f32) -> F32 {
        Value::F32(value)
    }
    #[must_use]
    pub const fn imm64(&self, value: u64) -> U64 {
        Value::U64(value)
    }
    #[must_use]
    pub const fn imm64_i64(&self, value: i64) -> U64 {
        Value::U64(value as u64)
    }
    #[must_use]
    pub const fn imm64_f64(&self, value: f64) -> F64 {
        Value::F64(value)
    }

    // ---- Special / Control ----

    pub fn condition_ref(&mut self, value: U1) -> U1 {
        self.emit(Opcode::ConditionRef, &[value])
    }

    pub fn reference(&mut self, value: Value) {
        self.emit(Opcode::Reference, &[value]);
    }

    pub fn phi_move(&mut self, phi: InstRef, value: Value) {
        self.emit(Opcode::PhiMove, &[Value::Inst(phi), value]);
    }

    pub fn prologue(&mut self) {
        self.emit(Opcode::Prologue, &[]);
    }

    pub fn epilogue(&mut self) {
        self.emit(Opcode::Epilogue, &[]);
    }

    pub fn demote_to_helper_invocation(&mut self) {
        self.emit(Opcode::DemoteToHelperInvocation, &[]);
    }

    pub fn emit_vertex(&mut self, stream: U32) {
        self.emit(Opcode::EmitVertex, &[stream]);
    }

    pub fn end_primitive(&mut self, stream: U32) {
        self.emit(Opcode::EndPrimitive, &[stream]);
    }

    pub fn barrier(&mut self) {
        self.emit(Opcode::Barrier, &[]);
    }

    pub fn workgroup_memory_barrier(&mut self) {
        self.emit(Opcode::WorkgroupMemoryBarrier, &[]);
    }

    pub fn device_memory_barrier(&mut self) {
        self.emit(Opcode::DeviceMemoryBarrier, &[]);
    }

    // ---- Context Getters / Setters ----

    pub fn get_reg(&mut self, reg: Reg) -> U32 {
        self.emit(Opcode::GetRegister, &[Value::Reg(reg)])
    }

    pub fn set_reg(&mut self, reg: Reg, value: U32) {
        self.emit(Opcode::SetRegister, &[Value::Reg(reg), value]);
    }

    pub fn get_pred(&mut self, pred: Pred, is_negated: bool) -> U1 {
        if pred == Pred::PT {
            return self.imm1(!is_negated);
        }
        let value = self.emit(Opcode::GetPred, &[Value::Pred(pred)]);
        if is_negated { self.emit(Opcode::LogicalNot, &[value]) } else { value }
    }

    pub fn set_pred(&mut self, pred: Pred, value: U1) {
        if pred != Pred::PT {
            self.emit(Opcode::SetPred, &[Value::Pred(pred), value]);
        }
    }

    pub fn get_goto_variable(&mut self, id: u32) -> U1 {
        self.emit(Opcode::GetGotoVariable, &[Value::U32(id)])
    }

    pub fn set_goto_variable(&mut self, id: u32, value: U1) {
        self.emit(Opcode::SetGotoVariable, &[Value::U32(id), value]);
    }

    pub fn get_indirect_branch_variable(&mut self) -> U32 {
        self.emit(Opcode::GetIndirectBranchVariable, &[])
    }

    pub fn set_indirect_branch_variable(&mut self, value: U32) {
        self.emit(Opcode::SetIndirectBranchVariable, &[value]);
    }

    pub fn get_cbuf(&mut self, binding: U32, byte_offset: U32) -> U32 {
        self.emit(Opcode::GetCbufU32, &[binding, byte_offset])
    }

    pub fn get_cbuf_sized(
        &mut self,
        binding: U32,
        byte_offset: U32,
        bitsize: usize,
        is_signed: bool,
    ) -> Value {
        let op = match bitsize {
            8 => {
                if is_signed {
                    Opcode::GetCbufS8
                } else {
                    Opcode::GetCbufU8
                }
            }
            16 => {
                if is_signed {
                    Opcode::GetCbufS16
                } else {
                    Opcode::GetCbufU16
                }
            }
            32 => Opcode::GetCbufU32,
            64 => Opcode::GetCbufU32x2,
            _ => throw_invalid_argument(format!("Invalid bit size {bitsize}")),
        };
        self.emit(op, &[binding, byte_offset])
    }

    pub fn get_float_cbuf(&mut self, binding: U32, byte_offset: U32) -> F32 {
        self.emit(Opcode::GetCbufF32, &[binding, byte_offset])
    }

    pub fn get_z_flag(&mut self) -> U1 {
        self.emit(Opcode::GetZFlag, &[])
    }
    pub fn get_s_flag(&mut self) -> U1 {
        self.emit(Opcode::GetSFlag, &[])
    }
    pub fn get_c_flag(&mut self) -> U1 {
        self.emit(Opcode::GetCFlag, &[])
    }
    pub fn get_o_flag(&mut self) -> U1 {
        self.emit(Opcode::GetOFlag, &[])
    }

    pub fn set_z_flag(&mut self, value: U1) {
        self.emit(Opcode::SetZFlag, &[value]);
    }
    pub fn set_s_flag(&mut self, value: U1) {
        self.emit(Opcode::SetSFlag, &[value]);
    }
    pub fn set_c_flag(&mut self, value: U1) {
        self.emit(Opcode::SetCFlag, &[value]);
    }
    pub fn set_o_flag(&mut self, value: U1) {
        self.emit(Opcode::SetOFlag, &[value]);
    }

    pub fn condition(&mut self, cond: Condition) -> U1 {
        let flow_test = cond.flow_test();
        let (pred, is_negated) = cond.pred();
        if flow_test == FlowTest::T {
            return self.get_pred(pred, is_negated);
        }
        let p = self.get_pred(pred, is_negated);
        let f = self.get_flow_test_result(flow_test);
        self.logical_and(p, f)
    }

    pub fn get_flow_test_result(&mut self, flow_test: FlowTest) -> U1 {
        match flow_test {
            FlowTest::F => self.imm1(false),
            FlowTest::LT => {
                let s = self.get_s_flag();
                let z = self.get_z_flag();
                let nz = self.logical_not(z);
                let s_and_nz = self.logical_and(s, nz);
                let o = self.get_o_flag();
                self.logical_xor(s_and_nz, o)
            }
            FlowTest::EQ => {
                let s = self.get_s_flag();
                let ns = self.logical_not(s);
                let z = self.get_z_flag();
                self.logical_and(ns, z)
            }
            FlowTest::LE => {
                let s = self.get_s_flag();
                let z = self.get_z_flag();
                let o = self.get_o_flag();
                let z_or_o = self.logical_or(z, o);
                self.logical_xor(s, z_or_o)
            }
            FlowTest::GT => {
                let s = self.get_s_flag();
                let ns = self.logical_not(s);
                let o = self.get_o_flag();
                let ns_xor_o = self.logical_xor(ns, o);
                let z = self.get_z_flag();
                let nz = self.logical_not(z);
                self.logical_and(ns_xor_o, nz)
            }
            FlowTest::NE => {
                let z = self.get_z_flag();
                self.logical_not(z)
            }
            FlowTest::GE => {
                let s = self.get_s_flag();
                let o = self.get_o_flag();
                let s_xor_o = self.logical_xor(s, o);
                self.logical_not(s_xor_o)
            }
            FlowTest::NUM => {
                let s = self.get_s_flag();
                let ns = self.logical_not(s);
                let z = self.get_z_flag();
                let nz = self.logical_not(z);
                self.logical_or(ns, nz)
            }
            FlowTest::NaN => {
                let s = self.get_s_flag();
                let z = self.get_z_flag();
                self.logical_and(s, z)
            }
            FlowTest::LTU => {
                let s = self.get_s_flag();
                let o = self.get_o_flag();
                self.logical_xor(s, o)
            }
            FlowTest::EQU => self.get_z_flag(),
            FlowTest::LEU => {
                let s = self.get_s_flag();
                let o = self.get_o_flag();
                let s_xor_o = self.logical_xor(s, o);
                let z = self.get_z_flag();
                self.logical_or(s_xor_o, z)
            }
            FlowTest::GTU => {
                let s = self.get_s_flag();
                let ns = self.logical_not(s);
                let z = self.get_z_flag();
                let o = self.get_o_flag();
                let z_or_o = self.logical_or(z, o);
                self.logical_xor(ns, z_or_o)
            }
            FlowTest::NEU => {
                let s = self.get_s_flag();
                let z = self.get_z_flag();
                let nz = self.logical_not(z);
                self.logical_or(s, nz)
            }
            FlowTest::GEU => {
                let s = self.get_s_flag();
                let ns = self.logical_not(s);
                let z = self.get_z_flag();
                let ns_or_z = self.logical_or(ns, z);
                let o = self.get_o_flag();
                self.logical_xor(ns_or_z, o)
            }
            FlowTest::T => self.imm1(true),
            FlowTest::OFF => {
                let o = self.get_o_flag();
                self.logical_not(o)
            }
            FlowTest::LO => {
                let c = self.get_c_flag();
                self.logical_not(c)
            }
            FlowTest::SFF => {
                let s = self.get_s_flag();
                self.logical_not(s)
            }
            FlowTest::LS => {
                let z = self.get_z_flag();
                let c = self.get_c_flag();
                let nc = self.logical_not(c);
                self.logical_or(z, nc)
            }
            FlowTest::HI => {
                let c = self.get_c_flag();
                let z = self.get_z_flag();
                let nz = self.logical_not(z);
                self.logical_and(c, nz)
            }
            FlowTest::SFT => self.get_s_flag(),
            FlowTest::HS => self.get_c_flag(),
            FlowTest::OFT => self.get_o_flag(),
            FlowTest::RLE => {
                let s = self.get_s_flag();
                let z = self.get_z_flag();
                self.logical_or(s, z)
            }
            FlowTest::RGT => {
                let s = self.get_s_flag();
                let ns = self.logical_not(s);
                let z = self.get_z_flag();
                let nz = self.logical_not(z);
                self.logical_and(ns, nz)
            }
            FlowTest::FCSM_TR => self.imm1(false),
            FlowTest::CSM_TA
            | FlowTest::CSM_TR
            | FlowTest::CSM_MX
            | FlowTest::FCSM_TA
            | FlowTest::FCSM_MX => throw_not_implemented(format!("Flow test {flow_test}")),
        }
    }

    // ---- Attributes / Patch / ISBE / Outputs ----

    pub fn get_attribute(&mut self, attribute: Attribute) -> F32 {
        self.get_attribute_vertex(attribute, self.imm32(0))
    }

    pub fn get_attribute_vertex(&mut self, attribute: Attribute, vertex: U32) -> F32 {
        self.emit(Opcode::GetAttribute, &[Value::Attribute(attribute), vertex])
    }

    pub fn get_attribute_u32(&mut self, attribute: Attribute) -> U32 {
        self.get_attribute_u32_vertex(attribute, self.imm32(0))
    }

    pub fn get_attribute_u32_vertex(&mut self, attribute: Attribute, vertex: U32) -> U32 {
        self.emit(Opcode::GetAttributeU32, &[Value::Attribute(attribute), vertex])
    }

    pub fn set_attribute(&mut self, attribute: Attribute, value: F32, vertex: U32) {
        self.emit(Opcode::SetAttribute, &[Value::Attribute(attribute), value, vertex]);
    }

    pub fn get_attribute_indexed(&mut self, phys_address: U32) -> F32 {
        self.get_attribute_indexed_vertex(phys_address, self.imm32(0))
    }

    pub fn get_attribute_indexed_vertex(&mut self, phys_address: U32, vertex: U32) -> F32 {
        self.emit(Opcode::GetAttributeIndexed, &[phys_address, vertex])
    }

    pub fn set_attribute_indexed(&mut self, phys_address: U32, value: F32, vertex: U32) {
        self.emit(Opcode::SetAttributeIndexed, &[phys_address, value, vertex]);
    }

    pub fn get_patch(&mut self, patch: Patch) -> F32 {
        self.emit(Opcode::GetPatch, &[Value::Patch(patch)])
    }

    pub fn set_patch(&mut self, patch: Patch, value: F32) {
        self.emit(Opcode::SetPatch, &[Value::Patch(patch), value]);
    }

    pub fn isbe_read(&mut self, address: U32) -> U32 {
        self.emit(Opcode::IsbeRead, &[address])
    }

    pub fn isbe_read_output(&mut self, address: U32) -> U32 {
        self.emit(Opcode::IsbeReadOutput, &[address])
    }

    pub fn isbe_write_attribute(&mut self, address: U32, value: U32) {
        self.emit(Opcode::IsbeWriteAttribute, &[address, value]);
    }

    pub fn isbe_write_map_u8(&mut self, address: U32, value: U32) {
        self.emit(Opcode::IsbeWriteMapU8, &[address, value]);
    }

    pub fn isbe_write_map_u32(&mut self, address: U32, value: U32) {
        self.emit(Opcode::IsbeWriteMapU32, &[address, value]);
    }

    pub fn set_frag_color(&mut self, index: u32, component: u32, value: F32) {
        self.emit(Opcode::SetFragColor, &[Value::U32(index), Value::U32(component), value]);
    }

    pub fn set_sample_mask(&mut self, value: U32) {
        self.emit(Opcode::SetSampleMask, &[value]);
    }

    pub fn set_frag_depth(&mut self, value: F32) {
        self.emit(Opcode::SetFragDepth, &[value]);
    }

    // ---- Built-ins ----

    pub fn workgroup_id_x(&mut self) -> U32 {
        let v = self.emit(Opcode::WorkgroupId, &[]);
        self.composite_extract(v, 0)
    }
    pub fn workgroup_id_y(&mut self) -> U32 {
        let v = self.emit(Opcode::WorkgroupId, &[]);
        self.composite_extract(v, 1)
    }
    pub fn workgroup_id_z(&mut self) -> U32 {
        let v = self.emit(Opcode::WorkgroupId, &[]);
        self.composite_extract(v, 2)
    }

    pub fn local_invocation_id(&mut self) -> Value {
        self.emit(Opcode::LocalInvocationId, &[])
    }
    pub fn local_invocation_id_x(&mut self) -> U32 {
        let v = self.emit(Opcode::LocalInvocationId, &[]);
        self.composite_extract(v, 0)
    }
    pub fn local_invocation_id_y(&mut self) -> U32 {
        let v = self.emit(Opcode::LocalInvocationId, &[]);
        self.composite_extract(v, 1)
    }
    pub fn local_invocation_id_z(&mut self) -> U32 {
        let v = self.emit(Opcode::LocalInvocationId, &[]);
        self.composite_extract(v, 2)
    }

    pub fn invocation_id(&mut self) -> U32 {
        self.emit(Opcode::InvocationId, &[])
    }
    pub fn invocation_info(&mut self) -> U32 {
        self.emit(Opcode::InvocationInfo, &[])
    }
    pub fn sample_id(&mut self) -> U32 {
        self.emit(Opcode::SampleId, &[])
    }
    pub fn is_helper_invocation(&mut self) -> U1 {
        self.emit(Opcode::IsHelperInvocation, &[])
    }
    pub fn sr_w_scale_factor_xy(&mut self) -> U32 {
        self.emit(Opcode::SR_WScaleFactorXY, &[])
    }
    pub fn sr_w_scale_factor_z(&mut self) -> U32 {
        self.emit(Opcode::SR_WScaleFactorZ, &[])
    }
    pub fn y_direction(&mut self) -> F32 {
        self.emit(Opcode::YDirection, &[])
    }
    pub fn resolution_down_factor(&mut self) -> F32 {
        self.emit(Opcode::ResolutionDownFactor, &[])
    }
    pub fn render_area_width(&mut self) -> F32 {
        let v = self.emit(Opcode::RenderArea, &[]);
        self.composite_extract(v, 0)
    }
    pub fn render_area_height(&mut self) -> F32 {
        let v = self.emit(Opcode::RenderArea, &[]);
        self.composite_extract(v, 1)
    }
    pub fn lane_id(&mut self) -> U32 {
        self.emit(Opcode::LaneId, &[])
    }

    // ---- Global / Local / Shared Memory ----

    pub fn load_global_u8(&mut self, address: U64, coherent: bool) -> U32 {
        self.emit_flags(Opcode::LoadGlobalU8, u32::from(coherent), &[address])
    }
    pub fn load_global_s8(&mut self, address: U64, coherent: bool) -> U32 {
        self.emit_flags(Opcode::LoadGlobalS8, u32::from(coherent), &[address])
    }
    pub fn load_global_u16(&mut self, address: U64, coherent: bool) -> U32 {
        self.emit_flags(Opcode::LoadGlobalU16, u32::from(coherent), &[address])
    }
    pub fn load_global_s16(&mut self, address: U64, coherent: bool) -> U32 {
        self.emit_flags(Opcode::LoadGlobalS16, u32::from(coherent), &[address])
    }
    pub fn load_global_32(&mut self, address: U64, coherent: bool) -> U32 {
        self.emit_flags(Opcode::LoadGlobal32, u32::from(coherent), &[address])
    }
    pub fn load_global_64(&mut self, address: U64, coherent: bool) -> Value {
        self.emit_flags(Opcode::LoadGlobal64, u32::from(coherent), &[address])
    }
    pub fn load_global_128(&mut self, address: U64, coherent: bool) -> Value {
        self.emit_flags(Opcode::LoadGlobal128, u32::from(coherent), &[address])
    }

    pub fn write_global_u8(&mut self, address: U64, value: U32) {
        self.emit(Opcode::WriteGlobalU8, &[address, value]);
    }
    pub fn write_global_s8(&mut self, address: U64, value: U32) {
        self.emit(Opcode::WriteGlobalS8, &[address, value]);
    }
    pub fn write_global_u16(&mut self, address: U64, value: U32) {
        self.emit(Opcode::WriteGlobalU16, &[address, value]);
    }
    pub fn write_global_s16(&mut self, address: U64, value: U32) {
        self.emit(Opcode::WriteGlobalS16, &[address, value]);
    }
    pub fn write_global_32(&mut self, address: U64, value: U32) {
        self.emit(Opcode::WriteGlobal32, &[address, value]);
    }
    pub fn write_global_64(&mut self, address: U64, vector: Value) {
        self.emit(Opcode::WriteGlobal64, &[address, vector]);
    }
    pub fn write_global_128(&mut self, address: U64, vector: Value) {
        self.emit(Opcode::WriteGlobal128, &[address, vector]);
    }

    pub fn load_local(&mut self, word_offset: U32) -> U32 {
        self.emit(Opcode::LoadLocal, &[word_offset])
    }
    pub fn write_local(&mut self, word_offset: U32, value: U32) {
        self.emit(Opcode::WriteLocal, &[word_offset, value]);
    }

    pub fn load_shared(&mut self, bit_size: i32, is_signed: bool, offset: U32) -> Value {
        let op = match bit_size {
            8 => {
                if is_signed {
                    Opcode::LoadSharedS8
                } else {
                    Opcode::LoadSharedU8
                }
            }
            16 => {
                if is_signed {
                    Opcode::LoadSharedS16
                } else {
                    Opcode::LoadSharedU16
                }
            }
            32 => Opcode::LoadSharedU32,
            64 => Opcode::LoadSharedU64,
            128 => Opcode::LoadSharedU128,
            _ => throw_invalid_argument(format!("Invalid bit size {bit_size}")),
        };
        self.emit(op, &[offset])
    }

    pub fn write_shared(&mut self, bit_size: i32, offset: U32, value: Value) {
        let op = match bit_size {
            8 => Opcode::WriteSharedU8,
            16 => Opcode::WriteSharedU16,
            32 => Opcode::WriteSharedU32,
            64 => Opcode::WriteSharedU64,
            128 => Opcode::WriteSharedU128,
            _ => throw_invalid_argument(format!("Invalid bit size {bit_size}")),
        };
        self.emit(op, &[offset, value]);
    }

    // ---- Pseudo-ops ----

    pub fn get_zero_from_op(&mut self, op: Value) -> U1 {
        self.emit(Opcode::GetZeroFromOp, &[op])
    }
    pub fn get_sign_from_op(&mut self, op: Value) -> U1 {
        self.emit(Opcode::GetSignFromOp, &[op])
    }
    pub fn get_carry_from_op(&mut self, op: Value) -> U1 {
        self.emit(Opcode::GetCarryFromOp, &[op])
    }
    pub fn get_overflow_from_op(&mut self, op: Value) -> U1 {
        self.emit(Opcode::GetOverflowFromOp, &[op])
    }
    pub fn get_sparse_from_op(&mut self, op: Value) -> U1 {
        self.emit(Opcode::GetSparseFromOp, &[op])
    }
    pub fn get_in_bounds_from_op(&mut self, op: Value) -> U1 {
        self.emit(Opcode::GetInBoundsFromOp, &[op])
    }

    // ---- Matrix / Composites / Select ----

    pub fn tensor_mul_add(&mut self, a: Value, b: Value, c: Value, depth: u32) -> Value {
        if a.ty(self.arena) != Type::U32X4
            || b.ty(self.arena) != Type::U32X2
            || c.ty(self.arena) != Type::U32X2
            || (depth != 8 && depth != 16)
        {
            throw_invalid_argument("Invalid software matrix operands");
        }
        self.emit_flags(Opcode::TensorMulAdd, depth, &[a, b, c])
    }

    pub fn composite_construct_2(&mut self, e1: Value, e2: Value) -> Value {
        let t1 = e1.ty(self.arena);
        let t2 = e2.ty(self.arena);
        if t1 != t2 {
            throw_invalid_argument(format!("Mismatching types {t1} and {t2}"));
        }
        let op = match t1 {
            Type::U32 => Opcode::CompositeConstructU32x2,
            Type::F16 => Opcode::CompositeConstructF16x2,
            Type::F32 => Opcode::CompositeConstructF32x2,
            Type::F64 => Opcode::CompositeConstructF64x2,
            _ => throw_invalid_type(t1),
        };
        self.emit(op, &[e1, e2])
    }

    pub fn composite_construct_3(&mut self, e1: Value, e2: Value, e3: Value) -> Value {
        let t1 = e1.ty(self.arena);
        let t2 = e2.ty(self.arena);
        let t3 = e3.ty(self.arena);
        if t1 != t2 || t1 != t3 {
            throw_invalid_argument(format!("Mismatching types {t1}, {t2}, and {t3}"));
        }
        let op = match t1 {
            Type::U32 => Opcode::CompositeConstructU32x3,
            Type::F16 => Opcode::CompositeConstructF16x3,
            Type::F32 => Opcode::CompositeConstructF32x3,
            Type::F64 => Opcode::CompositeConstructF64x3,
            _ => throw_invalid_type(t1),
        };
        self.emit(op, &[e1, e2, e3])
    }

    pub fn composite_construct_4(&mut self, e1: Value, e2: Value, e3: Value, e4: Value) -> Value {
        let t1 = e1.ty(self.arena);
        let t2 = e2.ty(self.arena);
        let t3 = e3.ty(self.arena);
        let t4 = e4.ty(self.arena);
        if t1 != t2 || t1 != t3 || t1 != t4 {
            throw_invalid_argument(format!("Mismatching types {t1}, {t2}, {t3}, and {t4}"));
        }
        let op = match t1 {
            Type::U32 => Opcode::CompositeConstructU32x4,
            Type::F16 => Opcode::CompositeConstructF16x4,
            Type::F32 => Opcode::CompositeConstructF32x4,
            Type::F64 => Opcode::CompositeConstructF64x4,
            _ => throw_invalid_type(t1),
        };
        self.emit(op, &[e1, e2, e3, e4])
    }

    pub fn composite_extract(&mut self, vector: Value, element: usize) -> Value {
        let ty = vector.ty(self.arena);
        let (op, limit) = match ty {
            Type::U32X2 => (Opcode::CompositeExtractU32x2, 2),
            Type::U32X3 => (Opcode::CompositeExtractU32x3, 3),
            Type::U32X4 => (Opcode::CompositeExtractU32x4, 4),
            Type::F16X2 => (Opcode::CompositeExtractF16x2, 2),
            Type::F16X3 => (Opcode::CompositeExtractF16x3, 3),
            Type::F16X4 => (Opcode::CompositeExtractF16x4, 4),
            Type::F32X2 => (Opcode::CompositeExtractF32x2, 2),
            Type::F32X3 => (Opcode::CompositeExtractF32x3, 3),
            Type::F32X4 => (Opcode::CompositeExtractF32x4, 4),
            Type::F64X2 => (Opcode::CompositeExtractF64x2, 2),
            Type::F64X3 => (Opcode::CompositeExtractF64x3, 3),
            Type::F64X4 => (Opcode::CompositeExtractF64x4, 4),
            _ => throw_invalid_type(ty),
        };
        if element >= limit {
            throw_invalid_argument(format!("Out of bounds element {element}"));
        }
        self.emit(op, &[vector, Value::U32(element as u32)])
    }

    pub fn composite_insert(&mut self, vector: Value, object: Value, element: usize) -> Value {
        let ty = vector.ty(self.arena);
        let (op, limit) = match ty {
            Type::U32X2 => (Opcode::CompositeInsertU32x2, 2),
            Type::U32X3 => (Opcode::CompositeInsertU32x3, 3),
            Type::U32X4 => (Opcode::CompositeInsertU32x4, 4),
            Type::F16X2 => (Opcode::CompositeInsertF16x2, 2),
            Type::F16X3 => (Opcode::CompositeInsertF16x3, 3),
            Type::F16X4 => (Opcode::CompositeInsertF16x4, 4),
            Type::F32X2 => (Opcode::CompositeInsertF32x2, 2),
            Type::F32X3 => (Opcode::CompositeInsertF32x3, 3),
            Type::F32X4 => (Opcode::CompositeInsertF32x4, 4),
            Type::F64X2 => (Opcode::CompositeInsertF64x2, 2),
            Type::F64X3 => (Opcode::CompositeInsertF64x3, 3),
            Type::F64X4 => (Opcode::CompositeInsertF64x4, 4),
            _ => throw_invalid_type(ty),
        };
        if element >= limit {
            throw_invalid_argument(format!("Out of bounds element {element}"));
        }
        self.emit(op, &[vector, object, Value::U32(element as u32)])
    }

    pub fn select(&mut self, condition: U1, true_value: Value, false_value: Value) -> Value {
        let tt = true_value.ty(self.arena);
        let ft = false_value.ty(self.arena);
        if tt != ft {
            throw_invalid_argument(format!("Mismatching types {tt} and {ft}"));
        }
        let op = match tt {
            Type::U1 => Opcode::SelectU1,
            Type::U8 => Opcode::SelectU8,
            Type::U16 => Opcode::SelectU16,
            Type::U32 => Opcode::SelectU32,
            Type::U64 => Opcode::SelectU64,
            Type::F16 => Opcode::SelectF16,
            Type::F32 => Opcode::SelectF32,
            Type::F64 => Opcode::SelectF64,
            _ => throw_invalid_type(tt),
        };
        self.emit(op, &[condition, true_value, false_value])
    }

    // ---- Bitcast & Pack/Unpack ----

    pub fn bit_cast_u32_f32(&mut self, value: F32) -> U32 {
        self.emit(Opcode::BitCastU32F32, &[value])
    }
    pub fn bit_cast_f32_u32(&mut self, value: U32) -> F32 {
        self.emit(Opcode::BitCastF32U32, &[value])
    }
    pub fn bit_cast_u16_f16(&mut self, value: Value) -> U16 {
        self.emit(Opcode::BitCastU16F16, &[value])
    }
    pub fn bit_cast_f16_u16(&mut self, value: U16) -> Value {
        self.emit(Opcode::BitCastF16U16, &[value])
    }
    pub fn bit_cast_u64_f64(&mut self, value: F64) -> U64 {
        self.emit(Opcode::BitCastU64F64, &[value])
    }
    pub fn bit_cast_f64_u64(&mut self, value: U64) -> F64 {
        self.emit(Opcode::BitCastF64U64, &[value])
    }

    pub fn pack_uint_2x32(&mut self, vector: Value) -> U64 {
        self.emit(Opcode::PackUint2x32, &[vector])
    }
    pub fn unpack_uint_2x32(&mut self, value: U64) -> Value {
        self.emit(Opcode::UnpackUint2x32, &[value])
    }
    pub fn pack_float_2x16(&mut self, vector: Value) -> U32 {
        self.emit(Opcode::PackFloat2x16, &[vector])
    }
    pub fn unpack_float_2x16(&mut self, value: U32) -> Value {
        self.emit(Opcode::UnpackFloat2x16, &[value])
    }
    pub fn pack_half_2x16(&mut self, vector: Value) -> U32 {
        self.emit(Opcode::PackHalf2x16, &[vector])
    }
    pub fn unpack_half_2x16(&mut self, value: U32) -> Value {
        self.emit(Opcode::UnpackHalf2x16, &[value])
    }
    pub fn pack_double_2x32(&mut self, vector: Value) -> F64 {
        self.emit(Opcode::PackDouble2x32, &[vector])
    }
    pub fn unpack_double_2x32(&mut self, value: F64) -> Value {
        self.emit(Opcode::UnpackDouble2x32, &[value])
    }

    // ---- Floating-Point ----

    pub fn fp_add(&mut self, a: F16F32F64, b: F16F32F64, control: FpControl) -> F16F32F64 {
        let ta = a.ty(self.arena);
        let tb = b.ty(self.arena);
        if ta != tb {
            throw_invalid_argument(format!("Mismatching types {ta} and {tb}"));
        }
        let op = match ta {
            Type::F16 => Opcode::FPAdd16,
            Type::F32 => Opcode::FPAdd32,
            Type::F64 => Opcode::FPAdd64,
            _ => throw_invalid_type(ta),
        };
        self.emit_flags(op, control.to_raw(), &[a, b])
    }

    pub fn fp_mul(&mut self, a: F16F32F64, b: F16F32F64, control: FpControl) -> F16F32F64 {
        let ta = a.ty(self.arena);
        let tb = b.ty(self.arena);
        if ta != tb {
            throw_invalid_argument(format!("Mismatching types {ta} and {tb}"));
        }
        let op = match ta {
            Type::F16 => Opcode::FPMul16,
            Type::F32 => Opcode::FPMul32,
            Type::F64 => Opcode::FPMul64,
            _ => throw_invalid_type(ta),
        };
        self.emit_flags(op, control.to_raw(), &[a, b])
    }

    pub fn fp_fma(
        &mut self,
        a: F16F32F64,
        b: F16F32F64,
        c: F16F32F64,
        control: FpControl,
    ) -> F16F32F64 {
        let ta = a.ty(self.arena);
        let tb = b.ty(self.arena);
        let tc = c.ty(self.arena);
        if ta != tb || ta != tc {
            throw_invalid_argument(format!("Mismatching types {ta}, {tb}, and {tc}"));
        }
        let op = match ta {
            Type::F16 => Opcode::FPFma16,
            Type::F32 => Opcode::FPFma32,
            Type::F64 => Opcode::FPFma64,
            _ => throw_invalid_type(ta),
        };
        self.emit_flags(op, control.to_raw(), &[a, b, c])
    }

    pub fn fp_abs(&mut self, value: F16F32F64) -> F16F32F64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F16 => Opcode::FPAbs16,
            Type::F32 => Opcode::FPAbs32,
            Type::F64 => Opcode::FPAbs64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[value])
    }

    pub fn fp_neg(&mut self, value: F16F32F64) -> F16F32F64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F16 => Opcode::FPNeg16,
            Type::F32 => Opcode::FPNeg32,
            Type::F64 => Opcode::FPNeg64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[value])
    }

    pub fn fp_abs_neg(&mut self, value: F16F32F64, abs: bool, neg: bool) -> F16F32F64 {
        let mut res = value;
        if abs {
            res = self.fp_abs(res);
        }
        if neg {
            res = self.fp_neg(res);
        }
        res
    }

    pub fn fp_cos(&mut self, value: F32) -> F32 {
        self.emit(Opcode::FPCos, &[value])
    }
    pub fn fp_sin(&mut self, value: F32) -> F32 {
        self.emit(Opcode::FPSin, &[value])
    }
    pub fn fp_exp2(&mut self, value: F32) -> F32 {
        self.emit(Opcode::FPExp2, &[value])
    }
    pub fn fp_tanh(&mut self, value: F32) -> F32 {
        self.emit(Opcode::FPTanh, &[value])
    }
    pub fn fp_log2(&mut self, value: F32) -> F32 {
        self.emit(Opcode::FPLog2, &[value])
    }

    pub fn fp_recip(&mut self, value: F32F64) -> F32F64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F32 => Opcode::FPRecip32,
            Type::F64 => Opcode::FPRecip64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[value])
    }

    pub fn fp_recip_sqrt(&mut self, value: F32F64) -> F32F64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F32 => Opcode::FPRecipSqrt32,
            Type::F64 => Opcode::FPRecipSqrt64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[value])
    }

    pub fn fp_sqrt(&mut self, value: F32) -> F32 {
        self.emit(Opcode::FPSqrt, &[value])
    }

    pub fn fp_saturate(&mut self, value: F16F32F64) -> F16F32F64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F16 => Opcode::FPSaturate16,
            Type::F32 => Opcode::FPSaturate32,
            Type::F64 => Opcode::FPSaturate64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[value])
    }

    pub fn fp_clamp(
        &mut self,
        value: F16F32F64,
        min_value: F16F32F64,
        max_value: F16F32F64,
    ) -> F16F32F64 {
        let tv = value.ty(self.arena);
        let tmin = min_value.ty(self.arena);
        let tmax = max_value.ty(self.arena);
        if tv != tmin || tv != tmax {
            throw_invalid_argument(format!("Mismatching types {tv}, {tmin}, and {tmax}"));
        }
        let op = match tv {
            Type::F16 => Opcode::FPClamp16,
            Type::F32 => Opcode::FPClamp32,
            Type::F64 => Opcode::FPClamp64,
            _ => throw_invalid_type(tv),
        };
        self.emit(op, &[value, min_value, max_value])
    }

    pub fn fp_round_even(&mut self, value: F16F32F64, control: FpControl) -> F16F32F64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F16 => Opcode::FPRoundEven16,
            Type::F32 => Opcode::FPRoundEven32,
            Type::F64 => Opcode::FPRoundEven64,
            _ => throw_invalid_type(t),
        };
        self.emit_flags(op, control.to_raw(), &[value])
    }

    pub fn fp_floor(&mut self, value: F16F32F64, control: FpControl) -> F16F32F64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F16 => Opcode::FPFloor16,
            Type::F32 => Opcode::FPFloor32,
            Type::F64 => Opcode::FPFloor64,
            _ => throw_invalid_type(t),
        };
        self.emit_flags(op, control.to_raw(), &[value])
    }

    pub fn fp_ceil(&mut self, value: F16F32F64, control: FpControl) -> F16F32F64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F16 => Opcode::FPCeil16,
            Type::F32 => Opcode::FPCeil32,
            Type::F64 => Opcode::FPCeil64,
            _ => throw_invalid_type(t),
        };
        self.emit_flags(op, control.to_raw(), &[value])
    }

    pub fn fp_trunc(&mut self, value: F16F32F64, control: FpControl) -> F16F32F64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F16 => Opcode::FPTrunc16,
            Type::F32 => Opcode::FPTrunc32,
            Type::F64 => Opcode::FPTrunc64,
            _ => throw_invalid_type(t),
        };
        self.emit_flags(op, control.to_raw(), &[value])
    }

    pub fn fp_equal(
        &mut self,
        lhs: F16F32F64,
        rhs: F16F32F64,
        control: FpControl,
        ordered: bool,
    ) -> U1 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let op = match (tl, ordered) {
            (Type::F16, true) => Opcode::FPOrdEqual16,
            (Type::F16, false) => Opcode::FPUnordEqual16,
            (Type::F32, true) => Opcode::FPOrdEqual32,
            (Type::F32, false) => Opcode::FPUnordEqual32,
            (Type::F64, true) => Opcode::FPOrdEqual64,
            (Type::F64, false) => Opcode::FPUnordEqual64,
            _ => throw_invalid_type(tl),
        };
        self.emit_flags(op, control.to_raw(), &[lhs, rhs])
    }

    pub fn fp_not_equal(
        &mut self,
        lhs: F16F32F64,
        rhs: F16F32F64,
        control: FpControl,
        ordered: bool,
    ) -> U1 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let op = match (tl, ordered) {
            (Type::F16, true) => Opcode::FPOrdNotEqual16,
            (Type::F16, false) => Opcode::FPUnordNotEqual16,
            (Type::F32, true) => Opcode::FPOrdNotEqual32,
            (Type::F32, false) => Opcode::FPUnordNotEqual32,
            (Type::F64, true) => Opcode::FPOrdNotEqual64,
            (Type::F64, false) => Opcode::FPUnordNotEqual64,
            _ => throw_invalid_type(tl),
        };
        self.emit_flags(op, control.to_raw(), &[lhs, rhs])
    }

    pub fn fp_less_than(
        &mut self,
        lhs: F16F32F64,
        rhs: F16F32F64,
        control: FpControl,
        ordered: bool,
    ) -> U1 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let op = match (tl, ordered) {
            (Type::F16, true) => Opcode::FPOrdLessThan16,
            (Type::F16, false) => Opcode::FPUnordLessThan16,
            (Type::F32, true) => Opcode::FPOrdLessThan32,
            (Type::F32, false) => Opcode::FPUnordLessThan32,
            (Type::F64, true) => Opcode::FPOrdLessThan64,
            (Type::F64, false) => Opcode::FPUnordLessThan64,
            _ => throw_invalid_type(tl),
        };
        self.emit_flags(op, control.to_raw(), &[lhs, rhs])
    }

    pub fn fp_greater_than(
        &mut self,
        lhs: F16F32F64,
        rhs: F16F32F64,
        control: FpControl,
        ordered: bool,
    ) -> U1 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let op = match (tl, ordered) {
            (Type::F16, true) => Opcode::FPOrdGreaterThan16,
            (Type::F16, false) => Opcode::FPUnordGreaterThan16,
            (Type::F32, true) => Opcode::FPOrdGreaterThan32,
            (Type::F32, false) => Opcode::FPUnordGreaterThan32,
            (Type::F64, true) => Opcode::FPOrdGreaterThan64,
            (Type::F64, false) => Opcode::FPUnordGreaterThan64,
            _ => throw_invalid_type(tl),
        };
        self.emit_flags(op, control.to_raw(), &[lhs, rhs])
    }

    pub fn fp_less_than_equal(
        &mut self,
        lhs: F16F32F64,
        rhs: F16F32F64,
        control: FpControl,
        ordered: bool,
    ) -> U1 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let op = match (tl, ordered) {
            (Type::F16, true) => Opcode::FPOrdLessThanEqual16,
            (Type::F16, false) => Opcode::FPUnordLessThanEqual16,
            (Type::F32, true) => Opcode::FPOrdLessThanEqual32,
            (Type::F32, false) => Opcode::FPUnordLessThanEqual32,
            (Type::F64, true) => Opcode::FPOrdLessThanEqual64,
            (Type::F64, false) => Opcode::FPUnordLessThanEqual64,
            _ => throw_invalid_type(tl),
        };
        self.emit_flags(op, control.to_raw(), &[lhs, rhs])
    }

    pub fn fp_greater_than_equal(
        &mut self,
        lhs: F16F32F64,
        rhs: F16F32F64,
        control: FpControl,
        ordered: bool,
    ) -> U1 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let op = match (tl, ordered) {
            (Type::F16, true) => Opcode::FPOrdGreaterThanEqual16,
            (Type::F16, false) => Opcode::FPUnordGreaterThanEqual16,
            (Type::F32, true) => Opcode::FPOrdGreaterThanEqual32,
            (Type::F32, false) => Opcode::FPUnordGreaterThanEqual32,
            (Type::F64, true) => Opcode::FPOrdGreaterThanEqual64,
            (Type::F64, false) => Opcode::FPUnordGreaterThanEqual64,
            _ => throw_invalid_type(tl),
        };
        self.emit_flags(op, control.to_raw(), &[lhs, rhs])
    }

    pub fn fp_is_nan(&mut self, value: F16F32F64) -> U1 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::F16 => Opcode::FPIsNan16,
            Type::F32 => Opcode::FPIsNan32,
            Type::F64 => Opcode::FPIsNan64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[value])
    }

    pub fn fp_ordered(&mut self, lhs: F16F32F64, rhs: F16F32F64) -> U1 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let nl = self.fp_is_nan(lhs);
        let not_nl = self.logical_not(nl);
        let nr = self.fp_is_nan(rhs);
        let not_nr = self.logical_not(nr);
        self.logical_and(not_nl, not_nr)
    }

    pub fn fp_unordered(&mut self, lhs: F16F32F64, rhs: F16F32F64) -> U1 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let nl = self.fp_is_nan(lhs);
        let nr = self.fp_is_nan(rhs);
        self.logical_or(nl, nr)
    }

    pub fn fp_max(&mut self, lhs: F32F64, rhs: F32F64, control: FpControl) -> F32F64 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let op = match tl {
            Type::F32 => Opcode::FPMax32,
            Type::F64 => Opcode::FPMax64,
            _ => throw_invalid_type(tl),
        };
        self.emit_flags(op, control.to_raw(), &[lhs, rhs])
    }

    pub fn fp_min(&mut self, lhs: F32F64, rhs: F32F64, control: FpControl) -> F32F64 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        let op = match tl {
            Type::F32 => Opcode::FPMin32,
            Type::F64 => Opcode::FPMin64,
            _ => throw_invalid_type(tl),
        };
        self.emit_flags(op, control.to_raw(), &[lhs, rhs])
    }

    // ---- Integer ----

    pub fn iadd(&mut self, a: U32U64, b: U32U64) -> U32U64 {
        let ta = a.ty(self.arena);
        let tb = b.ty(self.arena);
        if ta != tb {
            throw_invalid_argument(format!("Mismatching types {ta} and {tb}"));
        }
        let op = match ta {
            Type::U32 => Opcode::IAdd32,
            Type::U64 => Opcode::IAdd64,
            _ => throw_invalid_type(ta),
        };
        self.emit(op, &[a, b])
    }

    pub fn isub(&mut self, a: U32U64, b: U32U64) -> U32U64 {
        let ta = a.ty(self.arena);
        let tb = b.ty(self.arena);
        if ta != tb {
            throw_invalid_argument(format!("Mismatching types {ta} and {tb}"));
        }
        let op = match ta {
            Type::U32 => Opcode::ISub32,
            Type::U64 => Opcode::ISub64,
            _ => throw_invalid_type(ta),
        };
        self.emit(op, &[a, b])
    }

    pub fn imul(&mut self, a: U32, b: U32) -> U32 {
        self.emit(Opcode::IMul32, &[a, b])
    }

    pub fn idiv(&mut self, a: U32, b: U32, is_signed: bool) -> U32 {
        let op = if is_signed { Opcode::SDiv32 } else { Opcode::UDiv32 };
        self.emit(op, &[a, b])
    }

    pub fn ineg(&mut self, value: U32U64) -> U32U64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::U32 => Opcode::INeg32,
            Type::U64 => Opcode::INeg64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[value])
    }

    pub fn iabs(&mut self, value: U32U64) -> U32U64 {
        let t = value.ty(self.arena);
        let op = match t {
            Type::U32 => Opcode::IAbs32,
            Type::U64 => Opcode::IAbs64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[value])
    }

    pub fn shift_left_logical(&mut self, base: U32U64, shift: U32) -> U32U64 {
        let t = base.ty(self.arena);
        let op = match t {
            Type::U32 => Opcode::ShiftLeftLogical32,
            Type::U64 => Opcode::ShiftLeftLogical64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[base, shift])
    }

    pub fn shift_right_logical(&mut self, base: U32U64, shift: U32) -> U32U64 {
        let t = base.ty(self.arena);
        let op = match t {
            Type::U32 => Opcode::ShiftRightLogical32,
            Type::U64 => Opcode::ShiftRightLogical64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[base, shift])
    }

    pub fn shift_right_arithmetic(&mut self, base: U32U64, shift: U32) -> U32U64 {
        let t = base.ty(self.arena);
        let op = match t {
            Type::U32 => Opcode::ShiftRightArithmetic32,
            Type::U64 => Opcode::ShiftRightArithmetic64,
            _ => throw_invalid_type(t),
        };
        self.emit(op, &[base, shift])
    }

    pub fn bitwise_and(&mut self, a: U32, b: U32) -> U32 {
        self.emit(Opcode::BitwiseAnd32, &[a, b])
    }
    pub fn bitwise_or(&mut self, a: U32, b: U32) -> U32 {
        self.emit(Opcode::BitwiseOr32, &[a, b])
    }
    pub fn bitwise_xor(&mut self, a: U32, b: U32) -> U32 {
        self.emit(Opcode::BitwiseXor32, &[a, b])
    }
    pub fn bit_field_insert(&mut self, base: U32, insert: U32, offset: U32, count: U32) -> U32 {
        self.emit(Opcode::BitFieldInsert, &[base, insert, offset, count])
    }
    pub fn bit_field_extract(
        &mut self,
        base: U32,
        offset: U32,
        count: U32,
        is_signed: bool,
    ) -> U32 {
        let op = if is_signed { Opcode::BitFieldSExtract } else { Opcode::BitFieldUExtract };
        self.emit(op, &[base, offset, count])
    }
    pub fn bit_reverse(&mut self, value: U32) -> U32 {
        self.emit(Opcode::BitReverse32, &[value])
    }
    pub fn bit_count(&mut self, value: U32) -> U32 {
        self.emit(Opcode::BitCount32, &[value])
    }
    pub fn bitwise_not(&mut self, value: U32) -> U32 {
        self.emit(Opcode::BitwiseNot32, &[value])
    }

    pub fn find_s_msb(&mut self, value: U32) -> U32 {
        self.emit(Opcode::FindSMsb32, &[value])
    }
    pub fn find_u_msb(&mut self, value: U32) -> U32 {
        self.emit(Opcode::FindUMsb32, &[value])
    }
    pub fn smin(&mut self, a: U32, b: U32) -> U32 {
        self.emit(Opcode::SMin32, &[a, b])
    }
    pub fn umin(&mut self, a: U32, b: U32) -> U32 {
        self.emit(Opcode::UMin32, &[a, b])
    }
    pub fn imin(&mut self, a: U32, b: U32, is_signed: bool) -> U32 {
        if is_signed { self.smin(a, b) } else { self.umin(a, b) }
    }
    pub fn smax(&mut self, a: U32, b: U32) -> U32 {
        self.emit(Opcode::SMax32, &[a, b])
    }
    pub fn umax(&mut self, a: U32, b: U32) -> U32 {
        self.emit(Opcode::UMax32, &[a, b])
    }
    pub fn imax(&mut self, a: U32, b: U32, is_signed: bool) -> U32 {
        if is_signed { self.smax(a, b) } else { self.umax(a, b) }
    }
    pub fn sclamp(&mut self, value: U32, min: U32, max: U32) -> U32 {
        self.emit(Opcode::SClamp32, &[value, min, max])
    }
    pub fn uclamp(&mut self, value: U32, min: U32, max: U32) -> U32 {
        self.emit(Opcode::UClamp32, &[value, min, max])
    }

    pub fn iless_than(&mut self, lhs: U32, rhs: U32, is_signed: bool) -> U1 {
        let op = if is_signed { Opcode::SLessThan } else { Opcode::ULessThan };
        self.emit(op, &[lhs, rhs])
    }

    pub fn iequal(&mut self, lhs: U32U64, rhs: U32U64) -> U1 {
        let tl = lhs.ty(self.arena);
        let tr = rhs.ty(self.arena);
        if tl != tr {
            throw_invalid_argument(format!("Mismatching types {tl} and {tr}"));
        }
        match tl {
            Type::U32 => self.emit(Opcode::IEqual, &[lhs, rhs]),
            Type::U64 => {
                let lv = self.unpack_uint_2x32(lhs);
                let rv = self.unpack_uint_2x32(rhs);
                let l0 = self.composite_extract(lv, 0);
                let r0 = self.composite_extract(rv, 0);
                let eq0 = self.iequal(l0, r0);
                let l1 = self.composite_extract(lv, 1);
                let r1 = self.composite_extract(rv, 1);
                let eq1 = self.iequal(l1, r1);
                self.logical_and(eq0, eq1)
            }
            _ => throw_invalid_type(tl),
        }
    }

    pub fn iless_than_equal(&mut self, lhs: U32, rhs: U32, is_signed: bool) -> U1 {
        let op = if is_signed { Opcode::SLessThanEqual } else { Opcode::ULessThanEqual };
        self.emit(op, &[lhs, rhs])
    }

    pub fn igreater_than(&mut self, lhs: U32, rhs: U32, is_signed: bool) -> U1 {
        let op = if is_signed { Opcode::SGreaterThan } else { Opcode::UGreaterThan };
        self.emit(op, &[lhs, rhs])
    }

    pub fn inot_equal(&mut self, lhs: U32, rhs: U32) -> U1 {
        self.emit(Opcode::INotEqual, &[lhs, rhs])
    }

    pub fn igreater_than_equal(&mut self, lhs: U32, rhs: U32, is_signed: bool) -> U1 {
        let op = if is_signed { Opcode::SGreaterThanEqual } else { Opcode::UGreaterThanEqual };
        self.emit(op, &[lhs, rhs])
    }

    // ---- Shared Atomics ----

    pub fn shared_atomic_iadd(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicIAdd32, &[ptr, val])
    }
    pub fn shared_atomic_smin(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicSMin32, &[ptr, val])
    }
    pub fn shared_atomic_umin(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicUMin32, &[ptr, val])
    }
    pub fn shared_atomic_imin(&mut self, ptr: U32, val: U32, is_signed: bool) -> U32 {
        if is_signed {
            self.shared_atomic_smin(ptr, val)
        } else {
            self.shared_atomic_umin(ptr, val)
        }
    }
    pub fn shared_atomic_smax(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicSMax32, &[ptr, val])
    }
    pub fn shared_atomic_umax(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicUMax32, &[ptr, val])
    }
    pub fn shared_atomic_imax(&mut self, ptr: U32, val: U32, is_signed: bool) -> U32 {
        if is_signed {
            self.shared_atomic_smax(ptr, val)
        } else {
            self.shared_atomic_umax(ptr, val)
        }
    }
    pub fn shared_atomic_inc(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicInc32, &[ptr, val])
    }
    pub fn shared_atomic_dec(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicDec32, &[ptr, val])
    }
    pub fn shared_atomic_and(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicAnd32, &[ptr, val])
    }
    pub fn shared_atomic_or(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicOr32, &[ptr, val])
    }
    pub fn shared_atomic_xor(&mut self, ptr: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicXor32, &[ptr, val])
    }
    pub fn shared_atomic_exchange(&mut self, ptr: U32, val: U32U64) -> U32U64 {
        let t = val.ty(self.arena);
        let op = match t {
            Type::U32 => Opcode::SharedAtomicExchange32,
            Type::U64 => Opcode::SharedAtomicExchange64,
            _ => throw_invalid_type(ptr.ty(self.arena)),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn shared_atomic_compare_exchange(&mut self, ptr: U32, cmp: U32, val: U32) -> U32 {
        self.emit(Opcode::SharedAtomicCompareExchange32, &[ptr, cmp, val])
    }

    // ---- Global Atomics ----

    pub fn global_atomic_iadd(&mut self, ptr: U64, val: U32U64) -> U32U64 {
        let op = match val.ty(self.arena) {
            Type::U32 => Opcode::GlobalAtomicIAdd32,
            Type::U64 => Opcode::GlobalAtomicIAdd64,
            t => throw_invalid_type(t),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn global_atomic_smin(&mut self, ptr: U64, val: U32U64) -> U32U64 {
        let op = match val.ty(self.arena) {
            Type::U32 => Opcode::GlobalAtomicSMin32,
            Type::U64 => Opcode::GlobalAtomicSMin64,
            t => throw_invalid_type(t),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn global_atomic_umin(&mut self, ptr: U64, val: U32U64) -> U32U64 {
        let op = match val.ty(self.arena) {
            Type::U32 => Opcode::GlobalAtomicUMin32,
            Type::U64 => Opcode::GlobalAtomicUMin64,
            t => throw_invalid_type(t),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn global_atomic_imin(&mut self, ptr: U64, val: U32U64, is_signed: bool) -> U32U64 {
        if is_signed {
            self.global_atomic_smin(ptr, val)
        } else {
            self.global_atomic_umin(ptr, val)
        }
    }
    pub fn global_atomic_smax(&mut self, ptr: U64, val: U32U64) -> U32U64 {
        let op = match val.ty(self.arena) {
            Type::U32 => Opcode::GlobalAtomicSMax32,
            Type::U64 => Opcode::GlobalAtomicSMax64,
            t => throw_invalid_type(t),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn global_atomic_umax(&mut self, ptr: U64, val: U32U64) -> U32U64 {
        let op = match val.ty(self.arena) {
            Type::U32 => Opcode::GlobalAtomicUMax32,
            Type::U64 => Opcode::GlobalAtomicUMax64,
            t => throw_invalid_type(t),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn global_atomic_imax(&mut self, ptr: U64, val: U32U64, is_signed: bool) -> U32U64 {
        if is_signed {
            self.global_atomic_smax(ptr, val)
        } else {
            self.global_atomic_umax(ptr, val)
        }
    }
    pub fn global_atomic_inc(&mut self, ptr: U64, val: U32) -> U32 {
        self.emit(Opcode::GlobalAtomicInc32, &[ptr, val])
    }
    pub fn global_atomic_dec(&mut self, ptr: U64, val: U32) -> U32 {
        self.emit(Opcode::GlobalAtomicDec32, &[ptr, val])
    }
    pub fn global_atomic_and(&mut self, ptr: U64, val: U32U64) -> U32U64 {
        let op = match val.ty(self.arena) {
            Type::U32 => Opcode::GlobalAtomicAnd32,
            Type::U64 => Opcode::GlobalAtomicAnd64,
            t => throw_invalid_type(t),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn global_atomic_or(&mut self, ptr: U64, val: U32U64) -> U32U64 {
        let op = match val.ty(self.arena) {
            Type::U32 => Opcode::GlobalAtomicOr32,
            Type::U64 => Opcode::GlobalAtomicOr64,
            t => throw_invalid_type(t),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn global_atomic_xor(&mut self, ptr: U64, val: U32U64) -> U32U64 {
        let op = match val.ty(self.arena) {
            Type::U32 => Opcode::GlobalAtomicXor32,
            Type::U64 => Opcode::GlobalAtomicXor64,
            t => throw_invalid_type(t),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn global_atomic_exchange(&mut self, ptr: U64, val: U32U64) -> U32U64 {
        let op = match val.ty(self.arena) {
            Type::U32 => Opcode::GlobalAtomicExchange32,
            Type::U64 => Opcode::GlobalAtomicExchange64,
            _ => throw_invalid_type(ptr.ty(self.arena)),
        };
        self.emit(op, &[ptr, val])
    }
    pub fn global_atomic_compare_exchange(&mut self, ptr: U64, cmp: U32, val: U32) -> U32 {
        self.emit(Opcode::GlobalAtomicCompareExchange32, &[ptr, cmp, val])
    }
    pub fn global_atomic_f32_add(&mut self, ptr: U64, val: Value, control: FpControl) -> F32 {
        self.emit_flags(Opcode::GlobalAtomicAddF32, control.to_raw(), &[ptr, val])
    }
    pub fn global_atomic_f16x2_add(&mut self, ptr: U64, val: Value, control: FpControl) -> Value {
        self.emit_flags(Opcode::GlobalAtomicAddF16x2, control.to_raw(), &[ptr, val])
    }
    pub fn global_atomic_f16x2_min(&mut self, ptr: U64, val: Value, control: FpControl) -> Value {
        self.emit_flags(Opcode::GlobalAtomicMinF16x2, control.to_raw(), &[ptr, val])
    }
    pub fn global_atomic_f16x2_max(&mut self, ptr: U64, val: Value, control: FpControl) -> Value {
        self.emit_flags(Opcode::GlobalAtomicMaxF16x2, control.to_raw(), &[ptr, val])
    }

    // ---- Logical ----

    pub fn logical_or(&mut self, a: U1, b: U1) -> U1 {
        self.emit(Opcode::LogicalOr, &[a, b])
    }
    pub fn logical_and(&mut self, a: U1, b: U1) -> U1 {
        self.emit(Opcode::LogicalAnd, &[a, b])
    }
    pub fn logical_xor(&mut self, a: U1, b: U1) -> U1 {
        self.emit(Opcode::LogicalXor, &[a, b])
    }
    pub fn logical_not(&mut self, value: U1) -> U1 {
        self.emit(Opcode::LogicalNot, &[value])
    }

    // ---- Conversions ----

    pub fn convert_f_to_s(&mut self, bitsize: usize, value: F16F32F64) -> U32U64 {
        let t = value.ty(self.arena);
        let op = match (bitsize, t) {
            (16, Type::F16) => Opcode::ConvertS16F16,
            (16, Type::F32) => Opcode::ConvertS16F32,
            (16, Type::F64) => Opcode::ConvertS16F64,
            (32, Type::F16) => Opcode::ConvertS32F16,
            (32, Type::F32) => Opcode::ConvertS32F32,
            (32, Type::F64) => Opcode::ConvertS32F64,
            (64, Type::F16) => Opcode::ConvertS64F16,
            (64, Type::F32) => Opcode::ConvertS64F32,
            (64, Type::F64) => Opcode::ConvertS64F64,
            (16 | 32 | 64, _) => throw_invalid_type(t),
            _ => throw_invalid_argument(format!("Invalid destination bitsize {bitsize}")),
        };
        self.emit(op, &[value])
    }

    pub fn convert_f_to_u(&mut self, bitsize: usize, value: F16F32F64) -> U32U64 {
        let t = value.ty(self.arena);
        let op = match (bitsize, t) {
            (16, Type::F16) => Opcode::ConvertU16F16,
            (16, Type::F32) => Opcode::ConvertU16F32,
            (16, Type::F64) => Opcode::ConvertU16F64,
            (32, Type::F16) => Opcode::ConvertU32F16,
            (32, Type::F32) => Opcode::ConvertU32F32,
            (32, Type::F64) => Opcode::ConvertU32F64,
            (64, Type::F16) => Opcode::ConvertU64F16,
            (64, Type::F32) => Opcode::ConvertU64F32,
            (64, Type::F64) => Opcode::ConvertU64F64,
            (16 | 32 | 64, _) => throw_invalid_type(t),
            _ => throw_invalid_argument(format!("Invalid destination bitsize {bitsize}")),
        };
        self.emit(op, &[value])
    }

    pub fn convert_f_to_i(&mut self, bitsize: usize, is_signed: bool, value: F16F32F64) -> U32U64 {
        if is_signed {
            self.convert_f_to_s(bitsize, value)
        } else {
            self.convert_f_to_u(bitsize, value)
        }
    }

    pub fn convert_s_to_f(
        &mut self,
        dest_bitsize: usize,
        src_bitsize: usize,
        value: Value,
        control: FpControl,
    ) -> F16F32F64 {
        let op = match (dest_bitsize, src_bitsize) {
            (16, 8) => Opcode::ConvertF16S8,
            (16, 16) => Opcode::ConvertF16S16,
            (16, 32) => Opcode::ConvertF16S32,
            (16, 64) => Opcode::ConvertF16S64,
            (32, 8) => Opcode::ConvertF32S8,
            (32, 16) => Opcode::ConvertF32S16,
            (32, 32) => Opcode::ConvertF32S32,
            (32, 64) => Opcode::ConvertF32S64,
            (64, 8) => Opcode::ConvertF64S8,
            (64, 16) => Opcode::ConvertF64S16,
            (64, 32) => Opcode::ConvertF64S32,
            (64, 64) => Opcode::ConvertF64S64,
            _ => throw_invalid_argument(format!(
                "Invalid bit size combination dst={dest_bitsize} src={src_bitsize}"
            )),
        };
        self.emit_flags(op, control.to_raw(), &[value])
    }

    pub fn convert_u_to_f(
        &mut self,
        dest_bitsize: usize,
        src_bitsize: usize,
        value: Value,
        control: FpControl,
    ) -> F16F32F64 {
        let op = match (dest_bitsize, src_bitsize) {
            (16, 8) => Opcode::ConvertF16U8,
            (16, 16) => Opcode::ConvertF16U16,
            (16, 32) => Opcode::ConvertF16U32,
            (16, 64) => Opcode::ConvertF16U64,
            (32, 8) => Opcode::ConvertF32U8,
            (32, 16) => Opcode::ConvertF32U16,
            (32, 32) => Opcode::ConvertF32U32,
            (32, 64) => Opcode::ConvertF32U64,
            (64, 8) => Opcode::ConvertF64U8,
            (64, 16) => Opcode::ConvertF64U16,
            (64, 32) => Opcode::ConvertF64U32,
            (64, 64) => Opcode::ConvertF64U64,
            _ => throw_invalid_argument(format!(
                "Invalid bit size combination dst={dest_bitsize} src={src_bitsize}"
            )),
        };
        self.emit_flags(op, control.to_raw(), &[value])
    }

    pub fn convert_i_to_f(
        &mut self,
        dest_bitsize: usize,
        src_bitsize: usize,
        is_signed: bool,
        value: Value,
        control: FpControl,
    ) -> F16F32F64 {
        if is_signed {
            self.convert_s_to_f(dest_bitsize, src_bitsize, value, control)
        } else {
            self.convert_u_to_f(dest_bitsize, src_bitsize, value, control)
        }
    }

    pub fn uconvert(&mut self, result_bitsize: usize, value: U8U16U32U64) -> U8U16U32U64 {
        let t = value.ty(self.arena);
        match (result_bitsize, t) {
            (8, Type::U8) | (16, Type::U16) | (32, Type::U32) | (64, Type::U64) => value,
            (8, Type::U32) => self.emit(Opcode::ConvertU8U32, &[value]),
            (16, Type::U32) => self.emit(Opcode::ConvertU16U32, &[value]),
            (32, Type::U8) => self.emit(Opcode::ConvertU32U8, &[value]),
            (32, Type::U16) => self.emit(Opcode::ConvertU32U16, &[value]),
            (32, Type::U64) => self.emit(Opcode::ConvertU32U64, &[value]),
            (64, Type::U32) => self.emit(Opcode::ConvertU64U32, &[value]),
            _ => throw_not_implemented(format!("Conversion from {t} to {result_bitsize} bits")),
        }
    }

    pub fn sconvert(&mut self, result_bitsize: usize, value: U8U16U32U64) -> U8U16U32U64 {
        let t = value.ty(self.arena);
        match (result_bitsize, t) {
            (32, Type::U8) => self.emit(Opcode::ConvertS32S8, &[value]),
            (32, Type::U16) => self.emit(Opcode::ConvertS32S16, &[value]),
            _ => throw_not_implemented(format!(
                "Signed Conversion from {t} to {result_bitsize} bits"
            )),
        }
    }

    pub fn fp_convert(
        &mut self,
        result_bitsize: usize,
        value: F16F32F64,
        control: FpControl,
    ) -> F16F32F64 {
        let t = value.ty(self.arena);
        match (result_bitsize, t) {
            (16, Type::F16) | (32, Type::F32) | (64, Type::F64) => value,
            (16, Type::F32) => self.emit_flags(Opcode::ConvertF16F32, control.to_raw(), &[value]),
            (16, Type::F64) => throw_logic_error("Illegal conversion from F64 to F16"),
            (32, Type::F16) => self.emit_flags(Opcode::ConvertF32F16, control.to_raw(), &[value]),
            (32, Type::F64) => self.emit_flags(Opcode::ConvertF32F64, control.to_raw(), &[value]),
            (64, Type::F16) => throw_logic_error("Illegal conversion from F16 to F64"),
            (64, Type::F32) => self.emit_flags(Opcode::ConvertF64F32, control.to_raw(), &[value]),
            _ => throw_not_implemented(format!("Conversion from {t} to {result_bitsize} bits")),
        }
    }

    // ---- Image / Texture ----

    fn make_lod_clamp_pair(&mut self, bias_lod: F32, lod_clamp: F32) -> Value {
        if !bias_lod.is_empty() && !lod_clamp.is_empty() {
            self.composite_construct_2(bias_lod, lod_clamp)
        } else if !bias_lod.is_empty() {
            bias_lod
        } else if !lod_clamp.is_empty() {
            lod_clamp
        } else {
            Value::Void
        }
    }

    pub fn image_sample_implicit_lod(
        &mut self,
        handle: Value,
        coords: Value,
        bias: F32,
        offset: Value,
        lod_clamp: F32,
        info: TextureInstInfo,
    ) -> Value {
        let bias_lc = self.make_lod_clamp_pair(bias, lod_clamp);
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageSampleImplicitLod
        } else {
            Opcode::BindlessImageSampleImplicitLod
        };
        self.emit_flags(op, info.raw, &[handle, coords, bias_lc, offset])
    }

    pub fn image_sample_explicit_lod(
        &mut self,
        handle: Value,
        coords: Value,
        lod: F32,
        offset: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageSampleExplicitLod
        } else {
            Opcode::BindlessImageSampleExplicitLod
        };
        self.emit_flags(op, info.raw, &[handle, coords, lod, offset])
    }

    pub fn image_sample_dref_implicit_lod(
        &mut self,
        handle: Value,
        coords: Value,
        dref: F32,
        bias: F32,
        offset: Value,
        lod_clamp: F32,
        info: TextureInstInfo,
    ) -> F32 {
        let bias_lc = self.make_lod_clamp_pair(bias, lod_clamp);
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageSampleDrefImplicitLod
        } else {
            Opcode::BindlessImageSampleDrefImplicitLod
        };
        self.emit_flags(op, info.raw, &[handle, coords, dref, bias_lc, offset])
    }

    pub fn image_sample_dref_explicit_lod(
        &mut self,
        handle: Value,
        coords: Value,
        dref: F32,
        lod: F32,
        offset: Value,
        info: TextureInstInfo,
    ) -> F32 {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageSampleDrefExplicitLod
        } else {
            Opcode::BindlessImageSampleDrefExplicitLod
        };
        self.emit_flags(op, info.raw, &[handle, coords, dref, lod, offset])
    }

    pub fn image_gather(
        &mut self,
        handle: Value,
        coords: Value,
        offset: Value,
        offset2: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageGather
        } else {
            Opcode::BindlessImageGather
        };
        self.emit_flags(op, info.raw, &[handle, coords, offset, offset2])
    }

    pub fn image_gather_dref(
        &mut self,
        handle: Value,
        coords: Value,
        offset: Value,
        offset2: Value,
        dref: F32,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageGatherDref
        } else {
            Opcode::BindlessImageGatherDref
        };
        self.emit_flags(op, info.raw, &[handle, coords, offset, offset2, dref])
    }

    pub fn image_fetch(
        &mut self,
        handle: Value,
        coords: Value,
        offset: Value,
        lod: U32,
        multisampling: U32,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageFetch
        } else {
            Opcode::BindlessImageFetch
        };
        self.emit_flags(op, info.raw, &[handle, coords, offset, lod, multisampling])
    }

    pub fn image_query_dimension(&mut self, handle: Value, lod: U32, skip_mips: U1) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageQueryDimensions
        } else {
            Opcode::BindlessImageQueryDimensions
        };
        self.emit(op, &[handle, lod, skip_mips])
    }

    pub fn image_query_dimension_info(
        &mut self,
        handle: Value,
        lod: U32,
        skip_mips: U1,
        info: TextureInstInfo,
    ) -> Value {
        self.emit_flags(Opcode::ImageQueryDimensions, info.raw, &[handle, lod, skip_mips])
    }

    pub fn image_query_lod(
        &mut self,
        handle: Value,
        coords: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageQueryLod
        } else {
            Opcode::BindlessImageQueryLod
        };
        self.emit_flags(op, info.raw, &[handle, coords])
    }

    pub fn image_gradient(
        &mut self,
        handle: Value,
        coords: Value,
        derivatives: Value,
        offset: Value,
        lod_clamp: F32,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageGradient
        } else {
            Opcode::BindlessImageGradient
        };
        self.emit_flags(op, info.raw, &[handle, coords, derivatives, offset, lod_clamp])
    }

    pub fn image_read(&mut self, handle: Value, coords: Value, info: TextureInstInfo) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageRead
        } else {
            Opcode::BindlessImageRead
        };
        self.emit_flags(op, info.raw, &[handle, coords])
    }

    pub fn image_write(
        &mut self,
        handle: Value,
        coords: Value,
        color: Value,
        info: TextureInstInfo,
    ) {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageWrite
        } else {
            Opcode::BindlessImageWrite
        };
        self.emit_flags(op, info.raw, &[handle, coords, color]);
    }

    pub fn image_atomic_iadd(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicIAdd32
        } else {
            Opcode::BindlessImageAtomicIAdd32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_smin(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicSMin32
        } else {
            Opcode::BindlessImageAtomicSMin32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_umin(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicUMin32
        } else {
            Opcode::BindlessImageAtomicUMin32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_imin(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        is_signed: bool,
        info: TextureInstInfo,
    ) -> Value {
        if is_signed {
            self.image_atomic_smin(handle, coords, value, info)
        } else {
            self.image_atomic_umin(handle, coords, value, info)
        }
    }
    pub fn image_atomic_smax(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicSMax32
        } else {
            Opcode::BindlessImageAtomicSMax32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_umax(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicUMax32
        } else {
            Opcode::BindlessImageAtomicUMax32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_imax(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        is_signed: bool,
        info: TextureInstInfo,
    ) -> Value {
        if is_signed {
            self.image_atomic_smax(handle, coords, value, info)
        } else {
            self.image_atomic_umax(handle, coords, value, info)
        }
    }
    pub fn image_atomic_inc(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicInc32
        } else {
            Opcode::BindlessImageAtomicInc32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_dec(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicDec32
        } else {
            Opcode::BindlessImageAtomicDec32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_and(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicAnd32
        } else {
            Opcode::BindlessImageAtomicAnd32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_or(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicOr32
        } else {
            Opcode::BindlessImageAtomicOr32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_xor(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicXor32
        } else {
            Opcode::BindlessImageAtomicXor32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }
    pub fn image_atomic_exchange(
        &mut self,
        handle: Value,
        coords: Value,
        value: Value,
        info: TextureInstInfo,
    ) -> Value {
        let op = if handle.is_immediate(self.arena) {
            Opcode::BoundImageAtomicExchange32
        } else {
            Opcode::BindlessImageAtomicExchange32
        };
        self.emit_flags(op, info.raw, &[handle, coords, value])
    }

    pub fn is_texture_scaled(&mut self, index: U32) -> U1 {
        self.emit(Opcode::IsTextureScaled, &[index])
    }
    pub fn is_image_scaled(&mut self, index: U32) -> U1 {
        self.emit(Opcode::IsImageScaled, &[index])
    }

    // ---- Warp / Derivatives ----

    pub fn vote_all(&mut self, value: U1) -> U1 {
        self.emit(Opcode::VoteAll, &[value])
    }
    pub fn vote_any(&mut self, value: U1) -> U1 {
        self.emit(Opcode::VoteAny, &[value])
    }
    pub fn vote_equal(&mut self, value: U1) -> U1 {
        self.emit(Opcode::VoteEqual, &[value])
    }
    pub fn subgroup_ballot(&mut self, value: U1) -> U32 {
        self.emit(Opcode::SubgroupBallot, &[value])
    }
    pub fn subgroup_eq_mask(&mut self) -> U32 {
        self.emit(Opcode::SubgroupEqMask, &[])
    }
    pub fn subgroup_lt_mask(&mut self) -> U32 {
        self.emit(Opcode::SubgroupLtMask, &[])
    }
    pub fn subgroup_le_mask(&mut self) -> U32 {
        self.emit(Opcode::SubgroupLeMask, &[])
    }
    pub fn subgroup_gt_mask(&mut self) -> U32 {
        self.emit(Opcode::SubgroupGtMask, &[])
    }
    pub fn subgroup_ge_mask(&mut self) -> U32 {
        self.emit(Opcode::SubgroupGeMask, &[])
    }
    pub fn shuffle_index(&mut self, value: U32, index: U32, clamp: U32, seg_mask: U32) -> U32 {
        self.emit(Opcode::ShuffleIndex, &[value, index, clamp, seg_mask])
    }
    pub fn shuffle_up(&mut self, value: U32, index: U32, clamp: U32, seg_mask: U32) -> U32 {
        self.emit(Opcode::ShuffleUp, &[value, index, clamp, seg_mask])
    }
    pub fn shuffle_down(&mut self, value: U32, index: U32, clamp: U32, seg_mask: U32) -> U32 {
        self.emit(Opcode::ShuffleDown, &[value, index, clamp, seg_mask])
    }
    pub fn shuffle_butterfly(&mut self, value: U32, index: U32, clamp: U32, seg_mask: U32) -> U32 {
        self.emit(Opcode::ShuffleButterfly, &[value, index, clamp, seg_mask])
    }
    pub fn quad_broadcast(&mut self, value: U32, lane: U32) -> U32 {
        self.emit(Opcode::QuadBroadcast, &[value, lane])
    }
    pub fn quad_swap(&mut self, value: U32, direction: U32) -> U32 {
        self.emit(Opcode::QuadSwap, &[value, direction])
    }
    pub fn fswizzle_add(&mut self, a: F32, b: F32, swizzle: U32, control: FpControl) -> F32 {
        self.emit_flags(Opcode::FSwizzleAdd, control.to_raw(), &[a, b, swizzle])
    }
    pub fn dpdx_fine(&mut self, a: F32) -> F32 {
        self.emit(Opcode::DPdxFine, &[a])
    }
    pub fn dpdy_fine(&mut self, a: F32) -> F32 {
        self.emit(Opcode::DPdyFine, &[a])
    }
    pub fn dpdx_coarse(&mut self, a: F32) -> F32 {
        self.emit(Opcode::DPdxCoarse, &[a])
    }
    pub fn dpdy_coarse(&mut self, a: F32) -> F32 {
        self.emit(Opcode::DPdyCoarse, &[a])
    }
}
