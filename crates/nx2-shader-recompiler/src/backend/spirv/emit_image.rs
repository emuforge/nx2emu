//! SPIR-V sampled texture, storage image, query, and rescaling emitters
//! (ported from upstream `emit_spirv_image.cpp`).

use crate::backend::sirit::{Id, Module, spv, valid_id};
use crate::backend::spirv::emit_context::EmitContext;
use crate::exception::throw_logic_error;
use crate::frontend::ir::{InstRef, IrArena, Opcode, TextureInstInfo, Value};
use crate::profile::Profile;
use crate::shader_info::{ImageFormat, TextureType};
use crate::stage::Stage;

#[derive(Clone, Copy, PartialEq, Eq)]
enum NonUniformKind {
    SampledImage,
    StorageImage,
    UniformTexelBuffer,
    StorageTexelBuffer,
}

fn is_non_uniform_supported(profile: &Profile, kind: NonUniformKind) -> bool {
    match kind {
        NonUniformKind::SampledImage => profile.support_sampled_image_array_nonuniform_indexing,
        NonUniformKind::StorageImage => profile.support_storage_image_array_nonuniform_indexing,
        NonUniformKind::UniformTexelBuffer => {
            profile.support_uniform_texel_buffer_array_nonuniform_indexing
        }
        NonUniformKind::StorageTexelBuffer => {
            profile.support_storage_texel_buffer_array_nonuniform_indexing
        }
    }
}

fn decorate_non_uniform(ctx: &mut EmitContext<'_>, object: Id) {
    if ctx.non_uniform_ids.insert(object.value) {
        ctx.decorate(object, spv::Decoration::NonUniform, &[]);
    }
}

fn is_provably_dynamically_uniform(arena: &IrArena, value: Value, depth: i32) -> bool {
    if value.is_immediate(arena) {
        return true;
    }
    if depth >= 8 {
        return false;
    }
    let Some(inst_ref) = value.try_inst_recursive(arena) else {
        return false;
    };
    let inst = arena.inst(inst_ref);
    match inst.opcode() {
        Opcode::GetCbufU32
        | Opcode::GetCbufU32x2
        | Opcode::IAdd32
        | Opcode::ISub32
        | Opcode::IMul32
        | Opcode::ShiftLeftLogical32
        | Opcode::ShiftRightLogical32
        | Opcode::ShiftRightArithmetic32
        | Opcode::BitwiseAnd32
        | Opcode::BitwiseOr32
        | Opcode::BitwiseXor32
        | Opcode::BitFieldUExtract
        | Opcode::BitFieldSExtract
        | Opcode::BitFieldInsert
        | Opcode::UMin32
        | Opcode::UMax32
        | Opcode::SMin32
        | Opcode::SMax32
        | Opcode::CompositeExtractU32x2
        | Opcode::CompositeExtractU32x3
        | Opcode::CompositeExtractU32x4 => {
            let n = inst.num_args();
            for i in 0..n {
                if !is_provably_dynamically_uniform(arena, inst.arg(i), depth + 1) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn mark_non_uniform(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    idx: Id,
    index: Value,
    kind: NonUniformKind,
) -> bool {
    let uniform_index =
        matches!(kind, NonUniformKind::UniformTexelBuffer | NonUniformKind::StorageTexelBuffer)
            && index.is_immediate(arena)
            || (!matches!(
                kind,
                NonUniformKind::UniformTexelBuffer | NonUniformKind::StorageTexelBuffer
            ) && is_provably_dynamically_uniform(arena, index, 0));
    if uniform_index || !is_non_uniform_supported(ctx.profile, kind) {
        return false;
    }
    decorate_non_uniform(ctx, idx);
    match kind {
        NonUniformKind::SampledImage => ctx.uses_nonuniform_sampled_image = true,
        NonUniformKind::StorageImage => ctx.uses_nonuniform_storage_image = true,
        NonUniformKind::UniformTexelBuffer => ctx.uses_nonuniform_uniform_texel_buffer = true,
        NonUniformKind::StorageTexelBuffer => ctx.uses_nonuniform_storage_texel_buffer = true,
    }
    true
}

struct ImageOperands {
    operands: Vec<Id>,
    mask: u32,
}

impl ImageOperands {
    fn new_sample(
        ctx: &mut EmitContext<'_>,
        arena: &IrArena,
        has_bias: bool,
        has_lod: bool,
        has_lod_clamp: bool,
        lod: Id,
        offset: Value,
    ) -> Self {
        let mut this = Self { operands: Vec::with_capacity(4), mask: 0 };
        let f32_1 = ctx.f32[1];
        if has_bias {
            let bias = if has_lod_clamp { ctx.op_composite_extract(f32_1, lod, &[0]) } else { lod };
            this.add1(spv::image_operands::BIAS, bias);
        }
        if has_lod {
            let lod_val =
                if has_lod_clamp { ctx.op_composite_extract(f32_1, lod, &[0]) } else { lod };
            this.add1(spv::image_operands::LOD, lod_val);
        }
        this.add_offset(ctx, arena, offset, false);
        if has_lod_clamp {
            let lod_clamp = if has_bias { ctx.op_composite_extract(f32_1, lod, &[1]) } else { lod };
            this.add1(spv::image_operands::MIN_LOD, lod_clamp);
        }
        this
    }

    fn new_gather(
        ctx: &mut EmitContext<'_>,
        arena: &IrArena,
        offset: Value,
        offset2: Value,
    ) -> Self {
        let mut this = Self { operands: Vec::with_capacity(4), mask: 0 };
        if offset2.is_empty() {
            this.add_offset(ctx, arena, offset, true);
            return this;
        }
        let v0 = offset.inst_recursive(arena);
        let v1 = offset2.inst_recursive(arena);
        if !arena.are_all_args_immediates(v0) || !arena.are_all_args_immediates(v1) {
            return this;
        }
        let op0 = arena.inst(v0).opcode();
        let op1 = arena.inst(v1).opcode();
        if op0 != op1 || op0 != Opcode::CompositeConstructU32x4 {
            throw_logic_error("Invalid PTP arguments");
        }
        let read = |r: InstRef, b: usize| arena.inst(r).arg(b).u32(arena) as i32;
        let s32_2 = ctx.s32[2];
        let four = ctx.const_u32(4);
        let arr_ty = ctx.type_array(s32_2, four);
        let c0 = ctx.sconst_i32x2(read(v0, 0), read(v0, 1));
        let c1 = ctx.sconst_i32x2(read(v0, 2), read(v0, 3));
        let c2 = ctx.sconst_i32x2(read(v1, 0), read(v1, 1));
        let c3 = ctx.sconst_i32x2(read(v1, 2), read(v1, 3));
        let offsets = ctx.constant_composite(arr_ty, &[c0, c1, c2, c3]);
        this.add1(spv::image_operands::CONST_OFFSETS, offsets);
        this
    }

    fn new_fetch(lod: Id, ms: Id) -> Self {
        let mut this = Self { operands: Vec::with_capacity(2), mask: 0 };
        if valid_id(lod) {
            this.add1(spv::image_operands::LOD, lod);
        }
        if valid_id(ms) {
            this.add1(spv::image_operands::SAMPLE, ms);
        }
        this
    }

    fn new_gradient(
        ctx: &mut EmitContext<'_>,
        arena: &IrArena,
        has_lod_clamp: bool,
        derivatives: Id,
        num_derivatives: u32,
        offset: Value,
        lod_clamp: Id,
    ) -> Self {
        if !valid_id(derivatives) {
            throw_logic_error("Derivatives must be present");
        }
        let mut this = Self { operands: Vec::with_capacity(4), mask: 0 };
        let f32_1 = ctx.f32[1];
        let mut deriv_x = Vec::with_capacity(num_derivatives as usize);
        let mut deriv_y = Vec::with_capacity(num_derivatives as usize);
        for i in 0..num_derivatives {
            deriv_x.push(ctx.op_composite_extract(f32_1, derivatives, &[i * 2]));
            deriv_y.push(ctx.op_composite_extract(f32_1, derivatives, &[i * 2 + 1]));
        }
        if num_derivatives == 1 {
            this.add2(spv::image_operands::GRAD, deriv_x[0], deriv_y[0]);
        } else {
            let f32_n = ctx.f32[num_derivatives as usize];
            let dx = ctx.op_composite_construct(f32_n, &deriv_x);
            let dy = ctx.op_composite_construct(f32_n, &deriv_y);
            this.add2(spv::image_operands::GRAD, dx, dy);
        }
        this.add_offset(ctx, arena, offset, false);
        if has_lod_clamp {
            this.add1(spv::image_operands::MIN_LOD, lod_clamp);
        }
        this
    }

    fn new_gradient_3d(
        ctx: &mut EmitContext<'_>,
        arena: &IrArena,
        has_lod_clamp: bool,
        derivatives_1: Id,
        derivatives_2: Id,
        offset: Value,
        lod_clamp: Id,
    ) -> Self {
        if !valid_id(derivatives_1) || !valid_id(derivatives_2) {
            throw_logic_error("Derivatives must be present");
        }
        let mut this = Self { operands: Vec::with_capacity(4), mask: 0 };
        let f32_1 = ctx.f32[1];
        let f32_3 = ctx.f32[3];
        let d1_0 = ctx.op_composite_extract(f32_1, derivatives_1, &[0]);
        let d1_2 = ctx.op_composite_extract(f32_1, derivatives_1, &[2]);
        let d2_0 = ctx.op_composite_extract(f32_1, derivatives_2, &[0]);
        let d1_1 = ctx.op_composite_extract(f32_1, derivatives_1, &[1]);
        let d1_3 = ctx.op_composite_extract(f32_1, derivatives_1, &[3]);
        let d2_1 = ctx.op_composite_extract(f32_1, derivatives_2, &[1]);
        let dx = ctx.op_composite_construct(f32_3, &[d1_0, d1_2, d2_0]);
        let dy = ctx.op_composite_construct(f32_3, &[d1_1, d1_3, d2_1]);
        this.add2(spv::image_operands::GRAD, dx, dy);
        this.add_offset(ctx, arena, offset, false);
        if has_lod_clamp {
            this.add1(spv::image_operands::MIN_LOD, lod_clamp);
        }
        this
    }

    fn add_offset(
        &mut self,
        ctx: &mut EmitContext<'_>,
        arena: &IrArena,
        offset: Value,
        runtime_offset_allowed: bool,
    ) {
        if offset.is_empty() {
            return;
        }
        if offset.is_immediate(arena) {
            let c = ctx.sconst_i32(offset.u32(arena) as i32);
            self.add1(spv::image_operands::CONST_OFFSET, c);
            return;
        }
        let inst_ref = offset.inst_recursive(arena);
        if arena.are_all_args_immediates(inst_ref) {
            let inst = arena.inst(inst_ref);
            match inst.opcode() {
                Opcode::CompositeConstructU32x2 => {
                    let c = ctx
                        .sconst_i32x2(inst.arg(0).u32(arena) as i32, inst.arg(1).u32(arena) as i32);
                    self.add1(spv::image_operands::CONST_OFFSET, c);
                    return;
                }
                Opcode::CompositeConstructU32x3 => {
                    let c = ctx.sconst_i32x3(
                        inst.arg(0).u32(arena) as i32,
                        inst.arg(1).u32(arena) as i32,
                        inst.arg(2).u32(arena) as i32,
                    );
                    self.add1(spv::image_operands::CONST_OFFSET, c);
                    return;
                }
                Opcode::CompositeConstructU32x4 => {
                    let c = ctx.sconst_i32x4(
                        inst.arg(0).u32(arena) as i32,
                        inst.arg(1).u32(arena) as i32,
                        inst.arg(2).u32(arena) as i32,
                        inst.arg(3).u32(arena) as i32,
                    );
                    self.add1(spv::image_operands::CONST_OFFSET, c);
                    return;
                }
                _ => {}
            }
        }
        if runtime_offset_allowed {
            let def = ctx.def(arena, offset);
            self.add1(spv::image_operands::OFFSET, def);
        }
    }

    fn add1(&mut self, new_mask: u32, v: Id) {
        self.mask |= new_mask;
        self.operands.push(v);
    }

    fn add2(&mut self, new_mask: u32, v1: Id, v2: Id) {
        self.mask |= new_mask;
        self.operands.push(v1);
        self.operands.push(v2);
    }

    fn mask_optional(&self) -> Option<u32> {
        if self.mask != 0 { Some(self.mask) } else { None }
    }
}

fn texture(ctx: &mut EmitContext<'_>, arena: &IrArena, info: TextureInstInfo, index: Value) -> Id {
    let def = ctx.textures[info.descriptor_index() as usize];
    if def.count > 1 {
        let idx = if index.is_immediate(arena) {
            ctx.const_u32(index.u32(arena))
        } else {
            ctx.def(arena, index)
        };
        let non_uniform = mark_non_uniform(ctx, arena, idx, index, NonUniformKind::SampledImage);
        let ptr = ctx.op_access_chain(def.pointer_type, def.id, &[idx]);
        let obj = ctx.op_load(def.sampled_type, ptr, &[]);
        if non_uniform {
            decorate_non_uniform(ctx, ptr);
            decorate_non_uniform(ctx, obj);
        }
        obj
    } else {
        ctx.op_load(def.sampled_type, def.id, &[])
    }
}

fn texture_image(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    info: TextureInstInfo,
    index: Value,
) -> Id {
    if info.ty() == TextureType::Buffer {
        let def = ctx.texture_buffers[info.descriptor_index() as usize];
        let ib_ty = ctx.image_buffer_type;
        if def.count > 1 {
            let idx = if index.is_immediate(arena) {
                ctx.const_u32(index.u32(arena))
            } else {
                ctx.def(arena, index)
            };
            let non_uniform =
                mark_non_uniform(ctx, arena, idx, index, NonUniformKind::UniformTexelBuffer);
            let ptr = ctx.op_access_chain(ib_ty, def.id, &[idx]);
            let obj = ctx.op_load(ib_ty, ptr, &[]);
            if non_uniform {
                decorate_non_uniform(ctx, ptr);
                decorate_non_uniform(ctx, obj);
            }
            return obj;
        }
        ctx.op_load(ib_ty, def.id, &[])
    } else {
        let def = ctx.textures[info.descriptor_index() as usize];
        if def.count > 1 {
            let idx = if index.is_immediate(arena) {
                ctx.const_u32(index.u32(arena))
            } else {
                ctx.def(arena, index)
            };
            let non_uniform =
                mark_non_uniform(ctx, arena, idx, index, NonUniformKind::SampledImage);
            let ptr = ctx.op_access_chain(def.pointer_type, def.id, &[idx]);
            let obj = ctx.op_load(def.sampled_type, ptr, &[]);
            let img = ctx.op_image(def.image_type, obj);
            if non_uniform {
                decorate_non_uniform(ctx, ptr);
                decorate_non_uniform(ctx, obj);
                decorate_non_uniform(ctx, img);
            }
            return img;
        }
        let loaded = ctx.op_load(def.sampled_type, def.id, &[]);
        ctx.op_image(def.image_type, loaded)
    }
}

struct StorageImage {
    image: Id,
    is_integer: bool,
    is_signed: bool,
}

fn storage_image(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    index: Value,
    info: TextureInstInfo,
) -> StorageImage {
    if info.ty() == TextureType::Buffer {
        let def = ctx.image_buffers[info.descriptor_index() as usize];
        if def.count > 1 {
            let idx = if index.is_immediate(arena) {
                ctx.const_u32(index.u32(arena))
            } else {
                ctx.def(arena, index)
            };
            let non_uniform =
                mark_non_uniform(ctx, arena, idx, index, NonUniformKind::StorageTexelBuffer);
            let ptr = ctx.op_access_chain(def.pointer_type, def.id, &[idx]);
            let img = ctx.op_load(def.image_type, ptr, &[]);
            if non_uniform {
                decorate_non_uniform(ctx, ptr);
                decorate_non_uniform(ctx, img);
            }
            return StorageImage {
                image: img,
                is_integer: def.is_integer,
                is_signed: def.is_signed,
            };
        }
        StorageImage {
            image: ctx.op_load(def.image_type, def.id, &[]),
            is_integer: def.is_integer,
            is_signed: def.is_signed,
        }
    } else {
        let def = ctx.images[info.descriptor_index() as usize];
        if def.count > 1 {
            let idx = if index.is_immediate(arena) {
                ctx.const_u32(index.u32(arena))
            } else {
                ctx.def(arena, index)
            };
            let non_uniform =
                mark_non_uniform(ctx, arena, idx, index, NonUniformKind::StorageImage);
            let ptr = ctx.op_access_chain(def.pointer_type, def.id, &[idx]);
            let img = ctx.op_load(def.image_type, ptr, &[]);
            if non_uniform {
                decorate_non_uniform(ctx, ptr);
                decorate_non_uniform(ctx, img);
            }
            return StorageImage {
                image: img,
                is_integer: def.is_integer,
                is_signed: def.is_signed,
            };
        }
        StorageImage {
            image: ctx.op_load(def.image_type, def.id, &[]),
            is_integer: def.is_integer,
            is_signed: def.is_signed,
        }
    }
}

fn is_texture_msaa(ctx: &EmitContext<'_>, info: TextureInstInfo) -> bool {
    info.ty() != TextureType::Buffer
        && ctx.textures[info.descriptor_index() as usize].is_multisample
}

fn is_texture_integer(ctx: &EmitContext<'_>, info: TextureInstInfo) -> bool {
    info.ty() != TextureType::Buffer && ctx.textures[info.descriptor_index() as usize].is_integer
}

fn decorate_sample(ctx: &mut EmitContext<'_>, info: TextureInstInfo, sample: Id) -> Id {
    if info.relaxed_precision() {
        ctx.decorate(sample, spv::Decoration::RelaxedPrecision, &[]);
    }
    sample
}

fn emit_maybe_sparse(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    result_type: Id,
    emit_sparse: impl FnOnce(&mut EmitContext<'_>, Id) -> Id,
    emit_normal: impl FnOnce(&mut EmitContext<'_>, Id) -> Id,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let Some(sparse) = arena.get_associated_pseudo_operation(inst, Opcode::GetSparseFromOp) else {
        let sample = emit_normal(ctx, result_type);
        return decorate_sample(ctx, info, sample);
    };
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let struct_type = ctx.type_struct(&[u32_1, result_type]);
    let sample = emit_sparse(ctx, struct_type);
    let resident_code = ctx.op_composite_extract(u32_1, sample, &[0]);
    let resident = ctx.op_image_sparse_texels_resident(u1, resident_code);
    arena.inst_mut(sparse).set_definition(resident.value);
    decorate_sample(ctx, info, sample);
    ctx.op_composite_extract(result_type, sample, &[1])
}

fn is_dynamic_ptp(arena: &IrArena, inst: InstRef, offset: Value, offset2: Value) -> bool {
    if offset2.is_empty()
        || offset.is_empty()
        || arena.get_associated_pseudo_operation(inst, Opcode::GetSparseFromOp).is_some()
    {
        return false;
    }
    let is_const =
        |v: Value| v.is_immediate(arena) || arena.are_all_args_immediates(v.inst_recursive(arena));
    !is_const(offset) || !is_const(offset2)
}

fn gather_dynamic_ptp(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    is_integer: bool,
    result_type: Id,
    offset: Value,
    offset2: Value,
    mut gather: impl FnMut(&mut EmitContext<'_>, Id) -> Id,
) -> Id {
    let packed = [ctx.def(arena, offset), ctx.def(arena, offset2)];
    let component_type = if is_integer { ctx.u32[1] } else { ctx.f32[1] };
    let u32_1 = ctx.u32[1];
    let s32_1 = ctx.s32[1];
    let s32_2 = ctx.s32[2];
    let mut texels = [Id::INVALID; 4];
    for (tap, slot) in texels.iter_mut().enumerate() {
        let vector = packed[tap / 2];
        let first = ((tap % 2) * 2) as u32;
        let e0 = ctx.op_composite_extract(u32_1, vector, &[first]);
        let e1 = ctx.op_composite_extract(u32_1, vector, &[first + 1]);
        let x = ctx.op_bitcast(s32_1, e0);
        let y = ctx.op_bitcast(s32_1, e1);
        let tap_offset = ctx.op_composite_construct(s32_2, &[x, y]);
        let gathered = gather(ctx, tap_offset);
        *slot = ctx.op_composite_extract(component_type, gathered, &[3]);
    }
    ctx.op_composite_construct(result_type, &texels)
}

fn is_scaled(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    index: Value,
    member_index: Id,
    base_index: u32,
) -> Id {
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let push_constant_u32 = ctx.type_pointer(spv::StorageClass::PushConstant, u32_1);
    let pc = ctx.rescaling_push_constants;
    let bit = if index.is_immediate(arena) {
        let index_value = index.u32(arena) + base_index;
        let word_index = ctx.const_u32(index_value / 32);
        let bit_index_mask = ctx.const_u32(1u32 << (index_value % 32));
        let ptr = ctx.op_access_chain(push_constant_u32, pc, &[member_index, word_index]);
        let word = ctx.op_load(u32_1, ptr, &[]);
        ctx.op_bitwise_and(u32_1, word, bit_index_mask)
    } else {
        let mut index_value = ctx.def(arena, index);
        if base_index != 0 {
            let base = ctx.const_u32(base_index);
            index_value = ctx.op_i_add(u32_1, index_value, base);
        }
        let five = ctx.const_u32(5);
        let mask31 = ctx.const_u32(31);
        let one = ctx.const_u32(1);
        let word_index = ctx.op_shift_right_logical(u32_1, index_value, five);
        let bit_index = ctx.op_bitwise_and(u32_1, index_value, mask31);
        let ptr = ctx.op_access_chain(push_constant_u32, pc, &[member_index, word_index]);
        let word = ctx.op_load(u32_1, ptr, &[]);
        let bit_index_mask = ctx.op_shift_left_logical(u32_1, one, bit_index);
        ctx.op_bitwise_and(u32_1, word, bit_index_mask)
    };
    let zero = ctx.u32_zero_value;
    ctx.op_i_not_equal(u1, bit, zero)
}

fn bit_test(ctx: &mut EmitContext<'_>, mask: Id, bit: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let one = ctx.const_u32(1);
    let zero = ctx.u32_zero_value;
    let shifted = ctx.op_shift_right_logical(u32_1, mask, bit);
    let bit_val = ctx.op_bitwise_and(u32_1, shifted, one);
    ctx.op_i_not_equal(u1, bit_val, zero)
}

fn image_gather_subpixel_offset(
    ctx: &mut EmitContext<'_>,
    info: TextureInstInfo,
    texture: Id,
    coords: Id,
) -> Id {
    let dim = match info.ty() {
        TextureType::Color2D | TextureType::Color2DRect => 2,
        TextureType::ColorArray2D | TextureType::ColorCube => 3,
        _ => return coords,
    };
    let nudge = ctx.const_f32(1.0 / 512.0);
    let u32_d = ctx.u32[dim];
    let f32_d = ctx.f32[dim];
    let zero_u = ctx.u32_zero_value;
    let zero_f = ctx.f32_zero_value;
    let image_size = ctx.op_image_query_size_lod(u32_d, texture, zero_u);
    let offset = if dim == 2 {
        ctx.constant_composite(f32_d, &[nudge, nudge])
    } else {
        ctx.constant_composite(f32_d, &[nudge, nudge, zero_f])
    };
    let size_f = ctx.op_convert_u_to_f(f32_d, image_size);
    let scaled_offset = ctx.op_f_div(f32_d, offset, size_f);
    ctx.op_f_add(f32_d, coords, scaled_offset)
}

fn add_offset_to_coordinates(
    ctx: &mut EmitContext<'_>,
    info: TextureInstInfo,
    coords: &mut Id,
    mut offset: Id,
) {
    if !valid_id(offset) {
        return;
    }
    let u32_1 = ctx.u32[1];
    let zero = ctx.u32_zero_value;
    let result_type = match info.ty() {
        TextureType::Buffer | TextureType::Color1D => ctx.u32[1],
        TextureType::ColorArray1D => {
            let u32_2 = ctx.u32[2];
            offset = ctx.op_composite_construct(u32_2, &[offset, zero]);
            u32_2
        }
        TextureType::Color2D | TextureType::Color2DRect => ctx.u32[2],
        TextureType::ColorArray2D => {
            let u32_3 = ctx.u32[3];
            let x = ctx.op_composite_extract(u32_1, offset, &[0]);
            let y = ctx.op_composite_extract(u32_1, offset, &[1]);
            offset = ctx.op_composite_construct(u32_3, &[x, y, zero]);
            u32_3
        }
        TextureType::Color3D => ctx.u32[3],
        TextureType::ColorCube | TextureType::ColorArrayCube => return,
    };
    *coords = ctx.op_i_add(result_type, *coords, offset);
}

pub fn emit_unreachable_image_op(_ctx: &mut EmitContext<'_>) -> Id {
    throw_logic_error("Unreachable instruction");
}

pub fn emit_image_sample_implicit_lod(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    bias_lc: Id,
    offset: Value,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let is_integer = is_texture_integer(ctx, info);
    let result_type = if is_integer { ctx.u32[4] } else { ctx.f32[4] };
    let tex = texture(ctx, arena, info, index);
    let color = if ctx.stage == Stage::Fragment {
        let operands = ImageOperands::new_sample(
            ctx,
            arena,
            info.has_bias(),
            false,
            info.has_lod_clamp(),
            bias_lc,
            offset,
        );
        let mask = operands.mask_optional();
        let ops = &operands.operands;
        emit_maybe_sparse(
            ctx,
            arena,
            inst,
            result_type,
            |c, ty| c.op_image_sparse_sample_implicit_lod(ty, tex, coords, mask, ops),
            |c, ty| c.op_image_sample_implicit_lod(ty, tex, coords, mask, ops),
        )
    } else {
        let lod = ctx.const_f32(0.0);
        let operands =
            ImageOperands::new_sample(ctx, arena, false, true, info.has_lod_clamp(), lod, offset);
        let mask = operands.mask;
        let ops = &operands.operands;
        emit_maybe_sparse(
            ctx,
            arena,
            inst,
            result_type,
            |c, ty| c.op_image_sparse_sample_explicit_lod(ty, tex, coords, mask, ops),
            |c, ty| c.op_image_sample_explicit_lod(ty, tex, coords, mask, ops),
        )
    };
    if is_integer {
        let f32_4 = ctx.f32[4];
        ctx.op_bitcast(f32_4, color)
    } else {
        color
    }
}

pub fn emit_image_sample_explicit_lod(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    lod: Id,
    offset: Value,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let is_integer = is_texture_integer(ctx, info);
    let result_type = if is_integer { ctx.u32[4] } else { ctx.f32[4] };
    let tex = texture(ctx, arena, info, index);
    let operands = ImageOperands::new_sample(ctx, arena, false, true, false, lod, offset);
    let mask = operands.mask;
    let ops = &operands.operands;
    let mut result = emit_maybe_sparse(
        ctx,
        arena,
        inst,
        result_type,
        |c, ty| c.op_image_sparse_sample_explicit_lod(ty, tex, coords, mask, ops),
        |c, ty| c.op_image_sample_explicit_lod(ty, tex, coords, mask, ops),
    );
    if cfg!(target_os = "android") && !is_integer && ctx.profile.fix_bloom_effects {
        let f32_4 = ctx.f32[4];
        let factor = ctx.const_f32(0.98);
        result = ctx.op_vector_times_scalar(f32_4, result, factor);
    }
    if is_integer {
        let f32_4 = ctx.f32[4];
        ctx.op_bitcast(f32_4, result)
    } else {
        result
    }
}

#[allow(clippy::too_many_arguments)]
pub fn emit_image_sample_dref_implicit_lod(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    dref: Id,
    bias_lc: Id,
    offset: Value,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let f32_1 = ctx.f32[1];
    let tex = texture(ctx, arena, info, index);
    if ctx.stage == Stage::Fragment {
        let operands = ImageOperands::new_sample(
            ctx,
            arena,
            info.has_bias(),
            false,
            info.has_lod_clamp(),
            bias_lc,
            offset,
        );
        let mask = operands.mask_optional();
        let ops = &operands.operands;
        emit_maybe_sparse(
            ctx,
            arena,
            inst,
            f32_1,
            |c, ty| c.op_image_sparse_sample_dref_implicit_lod(ty, tex, coords, dref, mask, ops),
            |c, ty| c.op_image_sample_dref_implicit_lod(ty, tex, coords, dref, mask, ops),
        )
    } else {
        let lod = ctx.const_f32(0.0);
        let operands = ImageOperands::new_sample(ctx, arena, false, true, false, lod, offset);
        let mask = operands.mask;
        let ops = &operands.operands;
        emit_maybe_sparse(
            ctx,
            arena,
            inst,
            f32_1,
            |c, ty| c.op_image_sparse_sample_dref_explicit_lod(ty, tex, coords, dref, mask, ops),
            |c, ty| c.op_image_sample_dref_explicit_lod(ty, tex, coords, dref, mask, ops),
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn emit_image_sample_dref_explicit_lod(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    dref: Id,
    lod: Id,
    offset: Value,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let f32_1 = ctx.f32[1];
    let tex = texture(ctx, arena, info, index);
    let operands = ImageOperands::new_sample(ctx, arena, false, true, false, lod, offset);
    let mask = operands.mask;
    let ops = &operands.operands;
    emit_maybe_sparse(
        ctx,
        arena,
        inst,
        f32_1,
        |c, ty| c.op_image_sparse_sample_dref_explicit_lod(ty, tex, coords, dref, mask, ops),
        |c, ty| c.op_image_sample_dref_explicit_lod(ty, tex, coords, dref, mask, ops),
    )
}

pub fn emit_image_gather(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    index: Value,
    mut coords: Id,
    offset: Value,
    offset2: Value,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let is_integer = is_texture_integer(ctx, info);
    let result_type = if is_integer { ctx.u32[4] } else { ctx.f32[4] };
    if ctx.profile.need_gather_subpixel_offset {
        let ti = texture_image(ctx, arena, info, index);
        coords = image_gather_subpixel_offset(ctx, info, ti, coords);
    }
    if is_dynamic_ptp(arena, inst, offset, offset2) {
        let tex = texture(ctx, arena, info, index);
        let component = ctx.const_u32(info.gather_component());
        let color =
            gather_dynamic_ptp(ctx, arena, is_integer, result_type, offset, offset2, |c, tap| {
                let s = c.op_image_gather(
                    result_type,
                    tex,
                    coords,
                    component,
                    Some(spv::image_operands::OFFSET),
                    &[tap],
                );
                decorate_sample(c, info, s)
            });
        return if is_integer {
            let f32_4 = ctx.f32[4];
            ctx.op_bitcast(f32_4, color)
        } else {
            color
        };
    }
    let operands = ImageOperands::new_gather(ctx, arena, offset, offset2);
    let tex = texture(ctx, arena, info, index);
    let comp = ctx.const_u32(info.gather_component());
    let mask = operands.mask_optional();
    let ops = &operands.operands;
    let color = emit_maybe_sparse(
        ctx,
        arena,
        inst,
        result_type,
        |c, ty| c.op_image_sparse_gather(ty, tex, coords, comp, mask, ops),
        |c, ty| c.op_image_gather(ty, tex, coords, comp, mask, ops),
    );
    if is_integer {
        let f32_4 = ctx.f32[4];
        ctx.op_bitcast(f32_4, color)
    } else {
        color
    }
}

#[allow(clippy::too_many_arguments)]
pub fn emit_image_gather_dref(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    index: Value,
    mut coords: Id,
    offset: Value,
    offset2: Value,
    dref: Id,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let is_integer = is_texture_integer(ctx, info);
    let result_type = if is_integer { ctx.u32[4] } else { ctx.f32[4] };
    if ctx.profile.need_gather_subpixel_offset {
        let ti = texture_image(ctx, arena, info, index);
        coords = image_gather_subpixel_offset(ctx, info, ti, coords);
    }
    if is_dynamic_ptp(arena, inst, offset, offset2) {
        let tex = texture(ctx, arena, info, index);
        let color =
            gather_dynamic_ptp(ctx, arena, is_integer, result_type, offset, offset2, |c, tap| {
                let s = c.op_image_dref_gather(
                    result_type,
                    tex,
                    coords,
                    dref,
                    Some(spv::image_operands::OFFSET),
                    &[tap],
                );
                decorate_sample(c, info, s)
            });
        return if is_integer {
            let f32_4 = ctx.f32[4];
            ctx.op_bitcast(f32_4, color)
        } else {
            color
        };
    }
    let operands = ImageOperands::new_gather(ctx, arena, offset, offset2);
    let tex = texture(ctx, arena, info, index);
    let mask = operands.mask_optional();
    let ops = &operands.operands;
    let color = emit_maybe_sparse(
        ctx,
        arena,
        inst,
        result_type,
        |c, ty| c.op_image_sparse_dref_gather(ty, tex, coords, dref, mask, ops),
        |c, ty| c.op_image_dref_gather(ty, tex, coords, dref, mask, ops),
    );
    if is_integer {
        let f32_4 = ctx.f32[4];
        ctx.op_bitcast(f32_4, color)
    } else {
        color
    }
}

#[allow(clippy::too_many_arguments)]
pub fn emit_image_fetch(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    index: Value,
    mut coords: Id,
    offset: Id,
    mut lod: Id,
    ms: Id,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let is_integer = is_texture_integer(ctx, info);
    let result_type = if is_integer { ctx.u32[4] } else { ctx.f32[4] };
    add_offset_to_coordinates(ctx, info, &mut coords, offset);
    if info.ty() == TextureType::Buffer || valid_id(ms) {
        lod = Id::INVALID;
    }
    let operands = ImageOperands::new_fetch(lod, ms);
    let img = texture_image(ctx, arena, info, index);
    let mask = operands.mask_optional();
    let ops = &operands.operands;
    let color = emit_maybe_sparse(
        ctx,
        arena,
        inst,
        result_type,
        |c, ty| c.op_image_sparse_fetch(ty, img, coords, mask, ops),
        |c, ty| c.op_image_fetch(ty, img, coords, mask, ops),
    );
    if is_integer {
        let f32_4 = ctx.f32[4];
        ctx.op_bitcast(f32_4, color)
    } else {
        color
    }
}

pub fn emit_image_query_dimensions(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    lod: Id,
    skip_mips_val: Value,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let image = texture_image(ctx, arena, info, index);
    let zero = ctx.u32_zero_value;
    let skip_mips = skip_mips_val.u1(arena);
    let is_msaa = is_texture_msaa(ctx, info);
    let u32_1 = ctx.u32[1];
    let u32_2 = ctx.u32[2];
    let u32_3 = ctx.u32[3];
    let u32_4 = ctx.u32[4];
    let mips = if skip_mips {
        zero
    } else if is_msaa {
        ctx.const_u32(1)
    } else {
        ctx.op_image_query_levels(u32_1, image)
    };
    let uses_lod = !is_msaa && info.ty() != TextureType::Buffer;
    let query = |c: &mut Module, ty: Id| {
        if uses_lod {
            c.op_image_query_size_lod(ty, image, lod)
        } else {
            c.op_image_query_size(ty, image)
        }
    };
    match info.ty() {
        TextureType::Color1D | TextureType::Buffer => {
            let q = query(&mut ctx.module, u32_1);
            ctx.op_composite_construct(u32_4, &[q, zero, zero, mips])
        }
        TextureType::ColorArray1D
        | TextureType::Color2D
        | TextureType::ColorCube
        | TextureType::Color2DRect => {
            let q = query(&mut ctx.module, u32_2);
            ctx.op_composite_construct(u32_4, &[q, zero, mips])
        }
        TextureType::ColorArray2D | TextureType::Color3D | TextureType::ColorArrayCube => {
            let q = query(&mut ctx.module, u32_3);
            ctx.op_composite_construct(u32_4, &[q, mips])
        }
    }
}

pub fn emit_image_query_lod(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let zero = ctx.f32_zero_value;
    let sampler = texture(ctx, arena, info, index);
    let f32_2 = ctx.f32[2];
    let f32_4 = ctx.f32[4];
    let q = ctx.op_image_query_lod(f32_2, sampler, coords);
    ctx.op_composite_construct(f32_4, &[q, zero, zero])
}

#[allow(clippy::too_many_arguments)]
pub fn emit_image_gradient(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    derivatives: Id,
    offset: Value,
    lod_clamp: Id,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let is_integer = is_texture_integer(ctx, info);
    let result_type = if is_integer { ctx.u32[4] } else { ctx.f32[4] };
    let operands = if info.num_derivatives() == 3 {
        let deriv2 = ctx.def(arena, offset);
        ImageOperands::new_gradient_3d(
            ctx,
            arena,
            info.has_lod_clamp(),
            derivatives,
            deriv2,
            Value::Void,
            lod_clamp,
        )
    } else {
        ImageOperands::new_gradient(
            ctx,
            arena,
            info.has_lod_clamp(),
            derivatives,
            info.num_derivatives(),
            offset,
            lod_clamp,
        )
    };
    let tex = texture(ctx, arena, info, index);
    let mask = operands.mask;
    let ops = &operands.operands;
    let color = emit_maybe_sparse(
        ctx,
        arena,
        inst,
        result_type,
        |c, ty| c.op_image_sparse_sample_explicit_lod(ty, tex, coords, mask, ops),
        |c, ty| c.op_image_sample_explicit_lod(ty, tex, coords, mask, ops),
    );
    if is_integer {
        let f32_4 = ctx.f32[4];
        ctx.op_bitcast(f32_4, color)
    } else {
        color
    }
}

pub fn emit_image_read(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
) -> Id {
    let info = arena.inst(inst).texture_inst_info();
    let u32_4 = ctx.u32[4];
    if info.image_format() == ImageFormat::Typeless
        && !ctx.profile.support_typeless_image_loads
        && (info.ty() == TextureType::Buffer
            || !ctx.images[info.descriptor_index() as usize].has_read_format)
    {
        return ctx.constant_null(u32_4);
    }
    let img = storage_image(ctx, arena, index, info);
    let result_type = if img.is_signed {
        ctx.s32[4]
    } else if img.is_integer {
        ctx.u32[4]
    } else {
        ctx.f32[4]
    };
    let mut color = emit_maybe_sparse(
        ctx,
        arena,
        inst,
        result_type,
        |c, ty| c.op_image_sparse_read(ty, img.image, coords, None, &[]),
        |c, ty| c.op_image_read(ty, img.image, coords, None, &[]),
    );
    if !img.is_integer || img.is_signed {
        color = ctx.op_bitcast(u32_4, color);
    }
    color
}

pub fn emit_image_write(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    mut color: Id,
) {
    let info = arena.inst(inst).texture_inst_info();
    let img = storage_image(ctx, arena, index, info);
    if img.is_signed {
        let s32_4 = ctx.s32[4];
        color = ctx.op_bitcast(s32_4, color);
    } else if !img.is_integer {
        let f32_4 = ctx.f32[4];
        color = ctx.op_bitcast(f32_4, color);
    }
    ctx.op_image_write(img.image, coords, color, None, &[]);
}

pub fn emit_is_texture_scaled(ctx: &mut EmitContext<'_>, arena: &IrArena, index: Value) -> Id {
    if ctx.profile.unified_descriptor_binding {
        let member_index = ctx.const_u32(ctx.rescaling_textures_member_index);
        let base = ctx.texture_rescaling_index;
        is_scaled(ctx, arena, index, member_index, base)
    } else {
        let f32_4 = ctx.f32[4];
        let f32_1 = ctx.f32[1];
        let u32_1 = ctx.u32[1];
        let uc = ctx.rescaling_uniform_constant;
        let composite = ctx.op_load(f32_4, uc, &[]);
        let mask_f32 = ctx.op_composite_extract(f32_1, composite, &[0]);
        let mask = ctx.op_bitcast(u32_1, mask_f32);
        let idx = ctx.def(arena, index);
        bit_test(ctx, mask, idx)
    }
}

pub fn emit_is_image_scaled(ctx: &mut EmitContext<'_>, arena: &IrArena, index: Value) -> Id {
    if ctx.profile.unified_descriptor_binding {
        let member_index = ctx.const_u32(ctx.rescaling_images_member_index);
        let base = ctx.image_rescaling_index;
        is_scaled(ctx, arena, index, member_index, base)
    } else {
        let f32_4 = ctx.f32[4];
        let f32_1 = ctx.f32[1];
        let u32_1 = ctx.u32[1];
        let uc = ctx.rescaling_uniform_constant;
        let composite = ctx.op_load(f32_4, uc, &[]);
        let mask_f32 = ctx.op_composite_extract(f32_1, composite, &[1]);
        let mask = ctx.op_bitcast(u32_1, mask_f32);
        let idx = ctx.def(arena, index);
        bit_test(ctx, mask, idx)
    }
}
