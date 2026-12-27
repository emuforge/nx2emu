//! SPIR-V HMMA / cooperative-matrix and software matrix multiply-add emitters
//! (ported from upstream `emit_spirv_tensor.cpp`).

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::backend::sirit::{Id, Module, spv, valid_id};
use crate::backend::spirv::emit_context::{CooperativeHmmaTypes, EmitContext};
use crate::backend::spirv::emit_spirv::COOPERATIVE_HMMA_TEST_LANE_WORDS;
use crate::exception::{throw_logic_error, throw_not_implemented};
use crate::frontend::ir::{AbstractSyntaxNode, InstRef, IrArena, Opcode, Program, Value};
use crate::profile::Profile;
use crate::shader_info::Info;
use crate::stage::Stage;

const GUEST_WARP_LANES: u32 = 32;
const LAYOUT_ROW_MAJOR: u32 = 0;
const LAYOUT_COLUMN_MAJOR: u32 = 1;
const HMMA_TILE_STRIDE: u32 = 12;
const TILE_SCRATCH_WORDS: u32 = 256;
const STAGED_VECTORS_PER_WARP: u32 = 48;
const STAGED_COLUMNS_VECTOR: u32 = 32;

fn supports_cooperative_hmma(program: &Program) -> bool {
    program.stage == Stage::Compute
        && program.workgroup_size[0] != 0
        && program.workgroup_size[0].is_multiple_of(GUEST_WARP_LANES)
        && !program.info.requires_coherent_global_memory
        && !program.info.requires_coherent_image_memory
}

fn declare_cooperative_matrices(module: &mut Module, spirv_version: u32) {
    module.add_extension("SPV_KHR_cooperative_matrix");
    module.add_capability(spv::Capability::CooperativeMatrixKHR);
    module.add_capability(spv::Capability::Float16);
    if spirv_version < 0x0001_0500 {
        module.add_extension("SPV_KHR_vulkan_memory_model");
    }
    module.add_capability(spv::Capability::VulkanMemoryModel);
    module.add_capability(spv::Capability::VulkanMemoryModelDeviceScope);
    module.set_memory_model(spv::AddressingModel::Logical, spv::MemoryModel::Vulkan);
}

fn define_matrix_type(
    module: &mut Module,
    u32_type: Id,
    component: Id,
    rows: u32,
    cols: u32,
    use_kind: spv::CooperativeMatrixUse,
) -> Id {
    let scope_c = module.constant(u32_type, spv::Scope::Subgroup as u32);
    let rows_c = module.constant(u32_type, rows);
    let cols_c = module.constant(u32_type, cols);
    let use_c = module.constant(u32_type, use_kind as u32);
    module.type_cooperative_matrix_khr(component, scope_c, rows_c, cols_c, use_c)
}

fn define_cooperative_hmma_types(
    module: &mut Module,
    u32_type: Id,
    rows: u32,
    columns: u32,
    spirv_version: u32,
) -> CooperativeHmmaTypes {
    declare_cooperative_matrices(module, spirv_version);
    let float16 = module.type_float(16);
    let float16x2 = module.type_vector(float16, 2);
    let matrix_a = define_matrix_type(
        module,
        u32_type,
        float16,
        rows,
        16,
        spv::CooperativeMatrixUse::MatrixAKHR,
    );
    let matrix_b = define_matrix_type(
        module,
        u32_type,
        float16,
        16,
        columns,
        spv::CooperativeMatrixUse::MatrixBKHR,
    );
    let matrix_c = define_matrix_type(
        module,
        u32_type,
        float16,
        rows,
        columns,
        spv::CooperativeMatrixUse::MatrixAccumulatorKHR,
    );
    CooperativeHmmaTypes {
        float16,
        float16x2,
        matrix_a,
        matrix_b,
        matrix_c,
        matrix_f32: Id::INVALID,
        product: matrix_c,
        rows,
    }
}

fn define_cooperative_hmma_tile_types(
    module: &mut Module,
    u32_type: Id,
    spirv_version: u32,
) -> CooperativeHmmaTypes {
    declare_cooperative_matrices(module, spirv_version);
    let float16 = module.type_float(16);
    let float32 = module.type_float(32);
    let float16x2 = module.type_vector(float16, 2);
    let matrix_f32 = define_matrix_type(
        module,
        u32_type,
        float32,
        8,
        8,
        spv::CooperativeMatrixUse::MatrixAccumulatorKHR,
    );
    let matrix_a =
        define_matrix_type(module, u32_type, float16, 8, 8, spv::CooperativeMatrixUse::MatrixAKHR);
    let matrix_b =
        define_matrix_type(module, u32_type, float16, 8, 8, spv::CooperativeMatrixUse::MatrixBKHR);
    let matrix_c = define_matrix_type(
        module,
        u32_type,
        float16,
        8,
        8,
        spv::CooperativeMatrixUse::MatrixAccumulatorKHR,
    );
    CooperativeHmmaTypes {
        float16,
        float16x2,
        matrix_a,
        matrix_b,
        matrix_c,
        matrix_f32,
        product: matrix_f32,
        rows: 16,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cooperative_hmma(
    module: &mut Module,
    types: &CooperativeHmmaTypes,
    u32_type: Id,
    u32x2_type: Id,
    a: Id,
    b: Id,
    c: Id,
    depth: u32,
) -> Id {
    let insert_word =
        |module: &mut Module, matrix_type: Id, mut matrix: Id, vector: Id, word: u32, slot: u32| {
            let w = module.op_composite_extract(u32_type, vector, &[word]);
            let halves = module.op_bitcast(types.float16x2, w);
            for half in 0..2u32 {
                let h = module.op_composite_extract(types.float16, halves, &[half]);
                matrix = module.op_composite_insert(matrix_type, h, matrix, &[slot * 2 + half]);
            }
            matrix
        };
    let insert_zero_word = |module: &mut Module, matrix_type: Id, mut matrix: Id, slot: u32| {
        let zero_u = module.constant(u32_type, 0u32);
        let zero_half = module.op_bitcast(types.float16x2, zero_u);
        for half in 0..2u32 {
            let h = module.op_composite_extract(types.float16, zero_half, &[half]);
            matrix = module.op_composite_insert(matrix_type, h, matrix, &[slot * 2 + half]);
        }
        matrix
    };

    const A_WORDS: [u32; 4] = [0, 2, 1, 3];
    let mut matrix_a = module.op_undef(types.matrix_a);
    for (slot, &aw) in A_WORDS.iter().enumerate() {
        if depth == 8 && aw >= 2 {
            matrix_a = insert_zero_word(module, types.matrix_a, matrix_a, slot as u32);
        } else {
            matrix_a = insert_word(module, types.matrix_a, matrix_a, a, aw, slot as u32);
        }
    }
    let mut matrix_b = module.op_undef(types.matrix_b);
    let mut matrix_c = module.op_undef(types.matrix_c);
    for slot in 0..2u32 {
        if depth == 8 && slot >= 1 {
            matrix_b = insert_zero_word(module, types.matrix_b, matrix_b, slot);
        } else {
            matrix_b = insert_word(module, types.matrix_b, matrix_b, b, slot, slot);
        }
        matrix_c = insert_word(module, types.matrix_c, matrix_c, c, slot, slot);
    }
    let matrix_d =
        module.op_cooperative_matrix_mul_add_khr(types.matrix_c, matrix_a, matrix_b, matrix_c);
    let extract_word = |module: &mut Module, word: u32| {
        let h0 = module.op_composite_extract(types.float16, matrix_d, &[word * 2]);
        let h1 = module.op_composite_extract(types.float16, matrix_d, &[word * 2 + 1]);
        let pair = module.op_composite_construct(types.float16x2, &[h0, h1]);
        module.op_bitcast(u32_type, pair)
    };
    let d0 = extract_word(module, 0);
    let d1 = extract_word(module, 1);
    module.op_composite_construct(u32x2_type, &[d0, d1])
}

fn shared_word(ctx: &mut EmitContext<'_>, index: Id) -> Id {
    let ptr_ty = ctx.shared_u32;
    let mem = ctx.shared_memory_u32;
    if ctx.uses_explicit_workgroup_layout {
        let zero = ctx.u32_zero_value;
        ctx.op_access_chain(ptr_ty, mem, &[zero, index])
    } else {
        ctx.op_access_chain(ptr_ty, mem, &[index])
    }
}

fn subgroup_barrier(ctx: &mut EmitContext<'_>) {
    let scope = ctx.const_u32(spv::Scope::Subgroup as u32);
    let sem = ctx.barrier_semantics(
        spv::memory_semantics::ACQUIRE_RELEASE | spv::memory_semantics::WORKGROUP_MEMORY,
    );
    ctx.op_control_barrier(scope, scope, sem);
}

fn exclusive_source(arena: &IrArena, value: Value) -> Option<InstRef> {
    let mut current = value;
    while current.is_identity(arena) {
        let copy = current.inst();
        if arena.inst(copy).use_count() != 1 {
            return None;
        }
        current = arena.inst(copy).arg(0);
    }
    if current.is_immediate(arena) { None } else { Some(current.inst()) }
}

fn chained_accumulator_source(arena: &IrArena, inst: InstRef) -> Option<InstRef> {
    let c = arena.inst(inst).arg(2);
    if c.is_immediate(arena) {
        return None;
    }
    let construct = c.inst_recursive(arena);
    let c_inst = arena.inst(construct);
    if c_inst.opcode() != Opcode::CompositeConstructU32x2 || c_inst.use_count() != 1 {
        return None;
    }
    let mut source: Option<InstRef> = None;
    for word in 0..2usize {
        let element = c_inst.arg(word);
        if element.is_immediate(arena) {
            return None;
        }
        let extract = exclusive_source(arena, element)?;
        let e_inst = arena.inst(extract);
        if e_inst.opcode() != Opcode::CompositeExtractU32x2
            || e_inst.use_count() != 1
            || !e_inst.arg(1).is_immediate(arena)
            || e_inst.arg(1).u32(arena) != word as u32
            || e_inst.arg(0).is_immediate(arena)
        {
            return None;
        }
        let result = e_inst.arg(0).inst_recursive(arena);
        if arena.inst(result).opcode() != Opcode::TensorMulAdd
            || source.is_some_and(|s| s != result)
        {
            return None;
        }
        source = Some(result);
    }
    let src = source?;
    (arena.inst(src).use_count() == 2).then_some(src)
}

fn has_zero_accumulator(arena: &IrArena, inst: InstRef) -> bool {
    let c = arena.inst(inst).arg(2);
    if c.is_immediate(arena) {
        return false;
    }
    let construct = c.inst_recursive(arena);
    let c_inst = arena.inst(construct);
    if c_inst.opcode() != Opcode::CompositeConstructU32x2 {
        return false;
    }
    for word in 0..2 {
        let element = c_inst.arg(word);
        if !element.is_immediate(arena) || element.u32(arena) != 0 {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn emit_cooperative_tensor_mul_add(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    types: CooperativeHmmaTypes,
    scratch_word: u32,
    inst: InstRef,
    a: Id,
    b: Id,
    c: Id,
) -> Id {
    let mut chained_source = chained_accumulator_source(arena, inst);
    if let Some(src) = chained_source
        && !ctx.hmma_chained_results.contains(&src)
    {
        chained_source = None;
    }
    let zero_c = chained_source.is_none() && has_zero_accumulator(arena, inst);
    let keep_d_matrix = ctx.hmma_chained_results.contains(&inst);

    if let Some(&paired) = ctx.hmma_paired_results.get(&inst) {
        return paired;
    }
    if ctx.hmma_pair_seconds.contains(&inst) {
        throw_logic_error("Second HMMA of a pair emitted before its first");
    }
    let partner = ctx.hmma_pairs.get(&inst).copied();

    let u32_1 = ctx.u32[1];
    let sg_local_var = ctx.subgroup_local_invocation_id;
    let raw_lane = ctx.op_load(u32_1, sg_local_var, &[]);
    let mask31 = ctx.const_u32(31);
    let lane = ctx.op_bitwise_and(u32_1, raw_lane, mask31);
    let sg_var = ctx.tensor_subgroup_id;
    let subgroup = ctx.op_load(u32_1, sg_var, &[]);
    let row = HMMA_TILE_STRIDE;
    let sw_c = ctx.const_u32(scratch_word);
    let sg_stride_c = ctx.const_u32(48 * row);
    let sg_off = ctx.op_i_mul(u32_1, subgroup, sg_stride_c);
    let base = ctx.op_i_add(u32_1, sw_c, sg_off);
    let tile_a = base;
    let off_16 = ctx.const_u32(16 * row);
    let off_32 = ctx.const_u32(32 * row);
    let tile_b = ctx.op_i_add(u32_1, base, off_16);
    let tile_c = ctx.op_i_add(u32_1, base, off_32);
    let two = ctx.const_u32(2);
    let three = ctx.const_u32(3);
    let four = ctx.const_u32(4);
    let g = ctx.op_shift_right_logical(u32_1, lane, two);
    let t = ctx.op_bitwise_and(u32_1, lane, three);
    let row_c = ctx.const_u32(row);
    let g_row = ctx.op_i_mul(u32_1, g, row_c);
    let row_lo = ctx.op_i_add(u32_1, g_row, t);
    let off_8 = ctx.const_u32(8 * row);
    let row_hi = ctx.op_i_add(u32_1, row_lo, off_8);
    let row_lo_4 = ctx.op_i_add(u32_1, row_lo, four);
    let row_hi_4 = ctx.op_i_add(u32_1, row_hi, four);

    let store = |ctx: &mut EmitContext<'_>, tile: Id, word: Id, value: Id| {
        let addr = ctx.op_i_add(u32_1, tile, word);
        let ptr = shared_word(ctx, addr);
        ctx.store_shared(ptr, value);
    };

    let mut reused: [Option<Id>; 2] = [None, None];
    if let Some(&sources) = ctx.hmma_operand_sources.get(&inst) {
        for operand in 0..2 {
            if let Some(source) = sources[operand] {
                let Some(&matrices) = ctx.hmma_operand_matrices.get(&source) else {
                    throw_logic_error("HMMA operand reused before its source was emitted");
                };
                reused[operand] = Some(matrices[operand]);
            }
        }
    }

    if reused[0].is_none() {
        let a0 = ctx.op_composite_extract(u32_1, a, &[0]);
        let a1 = ctx.op_composite_extract(u32_1, a, &[1]);
        let a2 = ctx.op_composite_extract(u32_1, a, &[2]);
        let a3 = ctx.op_composite_extract(u32_1, a, &[3]);
        store(ctx, tile_a, row_lo, a0);
        store(ctx, tile_a, row_hi, a1);
        store(ctx, tile_a, row_lo_4, a2);
        store(ctx, tile_a, row_hi_4, a3);
    }
    if reused[1].is_none() {
        let b0 = ctx.op_composite_extract(u32_1, b, &[0]);
        let b1 = ctx.op_composite_extract(u32_1, b, &[1]);
        store(ctx, tile_b, row_lo, b0);
        store(ctx, tile_b, row_lo_4, b1);
        if types.rows == 16 {
            if let Some(p) = partner {
                let partner_b = arena.inst(p).arg(1).inst_recursive(arena);
                let pb0 = ctx.def(arena, arena.inst(partner_b).arg(0));
                let pb1 = ctx.def(arena, arena.inst(partner_b).arg(1));
                store(ctx, tile_b, row_hi, pb0);
                store(ctx, tile_b, row_hi_4, pb1);
            } else {
                let z = ctx.u32_zero_value;
                store(ctx, tile_b, row_hi, z);
                store(ctx, tile_b, row_hi_4, z);
            }
        }
    }
    let c_from_tile = chained_source.is_none() && !zero_c;
    if c_from_tile {
        let c0 = ctx.op_composite_extract(u32_1, c, &[0]);
        let c1 = ctx.op_composite_extract(u32_1, c, &[1]);
        store(ctx, tile_c, row_lo, c0);
        store(ctx, tile_c, row_hi, c1);
    }
    subgroup_barrier(ctx);

    let stride = ctx.const_u32(row);
    let visible = ctx.shared_memory_access(spv::memory_access::MAKE_POINTER_VISIBLE);
    let available = ctx.shared_memory_access(spv::memory_access::MAKE_POINTER_AVAILABLE);
    let load_mat = |ctx: &mut EmitContext<'_>, ty: Id, tile: Id, layout: u32| {
        let layout_id = ctx.const_u32(layout);
        let ptr = shared_word(ctx, tile);
        ctx.op_cooperative_matrix_load_khr(ty, ptr, layout_id, stride, &visible)
    };

    let transposed = types.rows != 16;
    let acc_layout = if transposed { LAYOUT_COLUMN_MAJOR } else { LAYOUT_ROW_MAJOR };
    let operand_a = match reused[0] {
        Some(id) => id,
        None => load_mat(
            ctx,
            if transposed { types.matrix_b } else { types.matrix_a },
            tile_a,
            if transposed { LAYOUT_COLUMN_MAJOR } else { LAYOUT_ROW_MAJOR },
        ),
    };
    let operand_b = match reused[1] {
        Some(id) => id,
        None => load_mat(
            ctx,
            if transposed { types.matrix_a } else { types.matrix_b },
            tile_b,
            if transposed { LAYOUT_ROW_MAJOR } else { LAYOUT_COLUMN_MAJOR },
        ),
    };
    ctx.hmma_operand_matrices.insert(inst, [operand_a, operand_b]);
    let (matrix_lhs, matrix_rhs) =
        if transposed { (operand_b, operand_a) } else { (operand_a, operand_b) };
    let matrix_c = if let Some(src) = chained_source {
        *ctx.hmma_result_matrices.get(&src).unwrap_or_else(|| {
            throw_logic_error("Chained HMMA accumulator emitted before its source")
        })
    } else if zero_c {
        let z = ctx.u32_zero_value;
        let cast = ctx.op_bitcast(types.float16x2, z);
        let zero_half = ctx.op_composite_extract(types.float16, cast, &[0]);
        ctx.op_composite_construct(types.matrix_c, &[zero_half])
    } else {
        load_mat(ctx, types.matrix_c, tile_c, acc_layout)
    };

    let matrix_d =
        ctx.op_cooperative_matrix_mul_add_khr(types.matrix_c, matrix_lhs, matrix_rhs, matrix_c);
    let u32_2 = ctx.u32[2];
    if keep_d_matrix {
        ctx.hmma_result_matrices.insert(inst, matrix_d);
        if let Some(p) = partner {
            let undef = ctx.op_undef(u32_2);
            ctx.hmma_paired_results.insert(p, undef);
        }
        subgroup_barrier(ctx);
        return ctx.op_undef(u32_2);
    }

    let acc_layout_id = ctx.const_u32(acc_layout);
    let tile_c_ptr = shared_word(ctx, tile_c);
    ctx.op_cooperative_matrix_store_khr(tile_c_ptr, matrix_d, acc_layout_id, stride, &available);
    subgroup_barrier(ctx);

    let d0_addr = ctx.op_i_add(u32_1, tile_c, row_lo);
    let d1_addr = ctx.op_i_add(u32_1, tile_c, row_hi);
    let d0_ptr = shared_word(ctx, d0_addr);
    let d1_ptr = shared_word(ctx, d1_addr);
    let d0 = ctx.load_shared(u32_1, d0_ptr);
    let d1 = ctx.load_shared(u32_1, d1_ptr);
    if let Some(p) = partner {
        let p0_addr = ctx.op_i_add(u32_1, tile_c, row_lo_4);
        let p1_addr = ctx.op_i_add(u32_1, tile_c, row_hi_4);
        let p0_ptr = shared_word(ctx, p0_addr);
        let p1_ptr = shared_word(ctx, p1_addr);
        let p0 = ctx.load_shared(u32_1, p0_ptr);
        let p1 = ctx.load_shared(u32_1, p1_ptr);
        let paired_d = ctx.op_composite_construct(u32_2, &[p0, p1]);
        ctx.hmma_paired_results.insert(p, paired_d);
    }
    ctx.op_composite_construct(u32_2, &[d0, d1])
}

#[allow(clippy::too_many_arguments)]
fn emit_cooperative_tile_mul_add<F: FnMut(&mut Module, Id) -> Id>(
    module: &mut Module,
    types: &CooperativeHmmaTypes,
    u32_type: Id,
    u32x2_type: Id,
    lane: Id,
    base: Id,
    mut word_pointer: F,
    a: Id,
    b: Id,
    c: Id,
) -> Id {
    let workgroup = module.constant(u32_type, spv::Scope::Workgroup as u32);
    let subgroup = module.constant(u32_type, spv::Scope::Subgroup as u32);
    let visible = [
        spv::memory_access::MAKE_POINTER_VISIBLE | spv::memory_access::NON_PRIVATE_POINTER,
        workgroup.value,
    ];
    let available = [
        spv::memory_access::MAKE_POINTER_AVAILABLE | spv::memory_access::NON_PRIVATE_POINTER,
        workgroup.value,
    ];
    let barrier_sem = module.constant(
        u32_type,
        spv::memory_semantics::ACQUIRE_RELEASE
            | spv::memory_semantics::WORKGROUP_MEMORY
            | spv::memory_semantics::MAKE_AVAILABLE
            | spv::memory_semantics::MAKE_VISIBLE,
    );

    let tile_a = base;
    let c128 = module.constant(u32_type, 128u32);
    let c192 = module.constant(u32_type, 192u32);
    let tile_b = module.op_i_add(u32_type, base, c128);
    let tile_c = module.op_i_add(u32_type, base, c192);
    let c2 = module.constant(u32_type, 2u32);
    let c3 = module.constant(u32_type, 3u32);
    let c4 = module.constant(u32_type, 4u32);
    let c32 = module.constant(u32_type, 32u32);
    let c64 = module.constant(u32_type, 64u32);
    let c68 = module.constant(u32_type, 68u32);
    let g = module.op_shift_right_logical(u32_type, lane, c2);
    let t = module.op_bitwise_and(u32_type, lane, c3);
    let g_shl3 = module.op_shift_left_logical(u32_type, g, c3);
    let row = module.op_i_add(u32_type, g_shl3, t);
    let g_shl2 = module.op_shift_left_logical(u32_type, g, c2);
    let row_c = module.op_i_add(u32_type, g_shl2, t);

    let mut store = |module: &mut Module, tile: Id, word_off: Id, val: Id| {
        let addr = module.op_i_add(u32_type, tile, word_off);
        let ptr = word_pointer(module, addr);
        module.op_store(ptr, val, &available);
    };
    let a0 = module.op_composite_extract(u32_type, a, &[0]);
    let a1 = module.op_composite_extract(u32_type, a, &[1]);
    let a2 = module.op_composite_extract(u32_type, a, &[2]);
    let a3 = module.op_composite_extract(u32_type, a, &[3]);
    let b0 = module.op_composite_extract(u32_type, b, &[0]);
    let b1 = module.op_composite_extract(u32_type, b, &[1]);
    let c0 = module.op_composite_extract(u32_type, c, &[0]);
    let c1 = module.op_composite_extract(u32_type, c, &[1]);
    let row_64 = module.op_i_add(u32_type, row, c64);
    let row_4 = module.op_i_add(u32_type, row, c4);
    let row_68 = module.op_i_add(u32_type, row, c68);
    let row_c_32 = module.op_i_add(u32_type, row_c, c32);
    store(module, tile_a, row, a0);
    store(module, tile_a, row_64, a1);
    store(module, tile_a, row_4, a2);
    store(module, tile_a, row_68, a3);
    store(module, tile_b, row, b0);
    store(module, tile_b, row_4, b1);
    store(module, tile_c, row_c, c0);
    store(module, tile_c, row_c_32, c1);
    module.op_control_barrier(subgroup, subgroup, barrier_sem);

    let load_tile = |module: &mut Module,
                     wp: &mut F,
                     ty: Id,
                     tile: Id,
                     offset: u32,
                     layout: u32,
                     stride: u32| {
        let off_c = module.constant(u32_type, offset);
        let addr = module.op_i_add(u32_type, tile, off_c);
        let ptr = wp(module, addr);
        let layout_c = module.constant(u32_type, layout);
        let stride_c = module.constant(u32_type, stride);
        module.op_cooperative_matrix_load_khr(ty, ptr, layout_c, stride_c, &visible)
    };
    let mut matrix_b = [Id::INVALID; 2];
    for (group, slot) in matrix_b.iter_mut().enumerate() {
        *slot = load_tile(
            module,
            &mut word_pointer,
            types.matrix_b,
            tile_b,
            (group as u32) * 4,
            LAYOUT_COLUMN_MAJOR,
            8,
        );
    }
    let row_major_c = module.constant(u32_type, LAYOUT_ROW_MAJOR);
    for half in 0..2u32 {
        let c_tile = load_tile(
            module,
            &mut word_pointer,
            types.matrix_c,
            tile_c,
            half * 32,
            LAYOUT_ROW_MAJOR,
            4,
        );
        let mut accumulator = module.op_f_convert(types.matrix_f32, c_tile);
        for (group, &mb) in matrix_b.iter().enumerate() {
            let a_tile = load_tile(
                module,
                &mut word_pointer,
                types.matrix_a,
                tile_a,
                half * 64 + (group as u32) * 4,
                LAYOUT_ROW_MAJOR,
                8,
            );
            if group == 1 {
                let narrowed = module.op_f_convert(types.matrix_c, accumulator);
                accumulator = module.op_f_convert(types.matrix_f32, narrowed);
            }
            accumulator =
                module.op_cooperative_matrix_mul_add_khr(types.product, a_tile, mb, accumulator);
        }
        let d_tile = module.op_f_convert(types.matrix_c, accumulator);
        let off_c = module.constant(u32_type, half * 32);
        let addr = module.op_i_add(u32_type, tile_c, off_c);
        let ptr = word_pointer(module, addr);
        module.op_cooperative_matrix_store_khr(ptr, d_tile, row_major_c, c4, &available);
    }
    module.op_control_barrier(subgroup, subgroup, barrier_sem);

    let d0_addr = module.op_i_add(u32_type, tile_c, row_c);
    let d1_addr = module.op_i_add(u32_type, tile_c, row_c_32);
    let d0_ptr = word_pointer(module, d0_addr);
    let d1_ptr = word_pointer(module, d1_addr);
    let d0 = module.op_load(u32_type, d0_ptr, &visible);
    let d1 = module.op_load(u32_type, d1_ptr, &visible);
    module.op_composite_construct(u32x2_type, &[d0, d1])
}

pub fn uses_cooperative_hmma(profile: &Profile, program: &Program) -> bool {
    if !profile.support_cooperative_hmma || !supports_cooperative_hmma(program) {
        return false;
    }
    for &block in &program.post_order_blocks {
        for inst_ref in program.arena.block_iter(block) {
            let inst = program.arena.inst(inst_ref);
            if inst.opcode() == Opcode::TensorMulAdd {
                let depth = inst.flags_raw();
                if depth == 8 || depth == 16 {
                    return true;
                }
            }
        }
    }
    false
}

pub fn reserve_cooperative_hmma_scratch(profile: &Profile, program: &mut Program) -> Option<u32> {
    let tiles = profile.support_cooperative_hmma_8x8x8;
    if (!profile.support_cooperative_hmma_16x16x16
        && !profile.support_cooperative_hmma_8x16x16
        && !tiles)
        || !supports_cooperative_hmma(program)
    {
        return None;
    }
    let mut has_hmma = false;
    for &block in &program.post_order_blocks {
        for inst_ref in program.arena.block_iter(block) {
            if program.arena.inst(inst_ref).opcode() == Opcode::TensorMulAdd {
                has_hmma = true;
            }
        }
    }
    if !has_hmma || (tiles && !has_uniform_matrix_calls(program)) {
        return None;
    }
    let invocations =
        program.workgroup_size[0] * program.workgroup_size[1] * program.workgroup_size[2];
    let subgroups = invocations / GUEST_WARP_LANES;
    let scratch_offset = (program.shared_memory_size + 15) & !15;
    let words_per_subgroup = if tiles { TILE_SCRATCH_WORDS } else { 48 * HMMA_TILE_STRIDE };
    let total = scratch_offset + subgroups * words_per_subgroup * 4;
    if profile.max_compute_shared_memory_size != 0 && total > profile.max_compute_shared_memory_size
    {
        return None;
    }
    program.shared_memory_size = total;
    Some(scratch_offset / 4)
}

fn writes_shared_memory_or_synchronizes(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::WriteSharedU8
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
            | Opcode::Barrier
            | Opcode::VotedBarrier
            | Opcode::BarrierVoteInit
            | Opcode::BarrierVote
            | Opcode::WorkgroupMemoryBarrier
            | Opcode::DeviceMemoryBarrier
            | Opcode::WarpSharedMemoryBarrier
    )
}

type LoadEpochs = HashMap<InstRef, u64>;
type OperandWordKey = [u64; 4];

fn find_load_epochs(program: &Program) -> LoadEpochs {
    let mut epochs = HashMap::new();
    let mut epoch = 0u64;
    for &block in &program.blocks {
        epoch += 1;
        for inst_ref in program.arena.block_iter(block) {
            let op = program.arena.inst(inst_ref).opcode();
            if writes_shared_memory_or_synchronizes(op) {
                epoch += 1;
            } else if op == Opcode::LoadSharedU32 {
                epochs.insert(inst_ref, epoch);
            }
        }
    }
    epochs
}

fn key_of_operand_word(arena: &IrArena, word: Value, load_epochs: &LoadEpochs) -> OperandWordKey {
    if word.is_immediate(arena) {
        return [0, u64::from(word.u32(arena)), 0, 0];
    }
    let inst_ref = word.inst_recursive(arena);
    let inst = arena.inst(inst_ref);
    if inst.opcode() == Opcode::CompositeExtractU32x2
        && !inst.arg(0).is_immediate(arena)
        && inst.arg(1).is_immediate(arena)
    {
        let source = inst.arg(0).inst_recursive(arena);
        if arena.inst(source).opcode() == Opcode::TensorMulAdd {
            return [1, u64::from(source.0), u64::from(inst.arg(1).u32(arena)), 0];
        }
    }
    if inst.opcode() == Opcode::LoadSharedU32 {
        let address = inst.arg(0);
        let epoch = load_epochs[&inst_ref];
        return if address.is_immediate(arena) {
            [2, u64::from(address.u32(arena)), epoch, 0]
        } else {
            [3, u64::from(address.inst_recursive(arena).0), epoch, 0]
        };
    }
    [4, u64::from(inst_ref.0), 0, 0]
}

fn key_of_operand(
    arena: &IrArena,
    operand: Value,
    words: usize,
    load_epochs: &LoadEpochs,
) -> Option<Vec<OperandWordKey>> {
    if operand.is_immediate(arena) {
        return None;
    }
    let construct = operand.inst_recursive(arena);
    let expected =
        if words == 4 { Opcode::CompositeConstructU32x4 } else { Opcode::CompositeConstructU32x2 };
    let inst = arena.inst(construct);
    if inst.opcode() != expected {
        return None;
    }
    let mut key = Vec::with_capacity(words);
    for w in 0..words {
        key.push(key_of_operand_word(arena, inst.arg(w), load_epochs));
    }
    Some(key)
}

pub fn find_chained_hmma_results(program: &Program) -> HashSet<InstRef> {
    let mut results = HashSet::new();
    for &block in &program.blocks {
        for inst_ref in program.arena.block_iter(block) {
            if program.arena.inst(inst_ref).opcode() != Opcode::TensorMulAdd {
                continue;
            }
            if let Some(source) = chained_accumulator_source(&program.arena, inst_ref) {
                results.insert(source);
            }
        }
    }
    results
}

pub fn find_hmma_pairs(
    program: &Program,
    chained_results: &HashSet<InstRef>,
) -> HashMap<InstRef, InstRef> {
    let arena = &program.arena;
    let load_epochs = find_load_epochs(program);
    let mut pairs: HashMap<InstRef, InstRef> = HashMap::new();
    let mut chained_source_of: HashMap<InstRef, InstRef> = HashMap::new();
    let mut continuation_of: HashMap<InstRef, InstRef> = HashMap::new();

    for &block in &program.blocks {
        for inst_ref in arena.block_iter(block) {
            if arena.inst(inst_ref).opcode() != Opcode::TensorMulAdd {
                continue;
            }
            if let Some(source) = chained_accumulator_source(arena, inst_ref)
                && chained_results.contains(&source)
            {
                chained_source_of.insert(inst_ref, source);
                continuation_of.insert(source, inst_ref);
            }
        }
    }

    for &block in &program.blocks {
        let mut position: HashMap<InstRef, usize> = HashMap::new();
        let mut waiting: BTreeMap<Vec<OperandWordKey>, Vec<InstRef>> = BTreeMap::new();
        for (index, inst_ref) in arena.block_iter(block).enumerate() {
            position.insert(inst_ref, index);
            let inst = arena.inst(inst_ref);
            if inst.opcode() != Opcode::TensorMulAdd
                || inst.flags_raw() != 16
                || inst.arg(1).is_immediate(arena)
            {
                continue;
            }
            let Some(key) = key_of_operand(arena, inst.arg(0), 4, &load_epochs) else {
                continue;
            };
            let source = chained_source_of.get(&inst_ref).copied();
            let zero_c = source.is_none() && has_zero_accumulator(arena, inst_ref);
            if source.is_none() && !zero_c {
                continue;
            }
            let keeps_d = chained_results.contains(&inst_ref);
            let candidates = waiting.entry(key).or_default();
            let b_construct = inst.arg(1).inst_recursive(arena);
            let mut matched_idx = None;
            for (ci, &first) in candidates.iter().enumerate() {
                let first_source = chained_source_of.get(&first).copied();
                if zero_c != first_source.is_none() {
                    continue;
                }
                if !zero_c {
                    let fs = first_source.unwrap();
                    let s = source.unwrap();
                    if pairs.get(&fs).copied() != Some(s) {
                        continue;
                    }
                }
                if keeps_d != chained_results.contains(&first) {
                    continue;
                }
                let first_pos = position[&first];
                let b_inst = arena.inst(b_construct);
                let mut defined_before = b_inst.opcode() == Opcode::CompositeConstructU32x2;
                for w in 0..2 {
                    if !defined_before {
                        break;
                    }
                    let val = b_inst.arg(w);
                    if val.is_immediate(arena) {
                        continue;
                    }
                    let vr = val.inst_recursive(arena);
                    defined_before = position.get(&vr).is_none_or(|&pos| pos < first_pos);
                }
                if !defined_before {
                    continue;
                }
                pairs.insert(first, inst_ref);
                matched_idx = Some(ci);
                break;
            }
            if let Some(ci) = matched_idx {
                candidates.remove(ci);
            } else {
                candidates.push(inst_ref);
            }
        }
    }

    loop {
        let mut to_remove = Vec::new();
        for (&first, &second) in &pairs {
            let mut keep = true;
            if chained_results.contains(&first) {
                let next_first = continuation_of[&first];
                let next_second = continuation_of[&second];
                keep = pairs.get(&next_first).copied() == Some(next_second);
            }
            if keep && let Some(&src_first) = chained_source_of.get(&first) {
                let src_second = chained_source_of[&second];
                keep = pairs.get(&src_first).copied() == Some(src_second);
            }
            if !keep {
                to_remove.push(first);
            }
        }
        if to_remove.is_empty() {
            break;
        }
        for k in to_remove {
            pairs.remove(&k);
        }
    }
    pairs
}

pub fn find_hmma_operand_sources(
    program: &Program,
    pairs: &HashMap<InstRef, InstRef>,
) -> HashMap<InstRef, [Option<InstRef>; 2]> {
    let arena = &program.arena;
    let load_epochs = find_load_epochs(program);
    let mut sources: HashMap<InstRef, [Option<InstRef>; 2]> = HashMap::new();
    let seconds: HashSet<InstRef> = pairs.values().copied().collect();

    for &block in &program.blocks {
        let mut first: [BTreeMap<Vec<OperandWordKey>, InstRef>; 2] =
            [BTreeMap::new(), BTreeMap::new()];
        for inst_ref in arena.block_iter(block) {
            let inst = arena.inst(inst_ref);
            if inst.opcode() != Opcode::TensorMulAdd || seconds.contains(&inst_ref) {
                continue;
            }
            let partner = pairs.get(&inst_ref).copied();
            for (operand, first_map) in first.iter_mut().enumerate() {
                let Some(mut key) = key_of_operand(
                    arena,
                    inst.arg(operand),
                    if operand == 0 { 4 } else { 2 },
                    &load_epochs,
                ) else {
                    continue;
                };
                if operand == 1 {
                    match partner {
                        None => key.push([5, 0, 0, 0]),
                        Some(p) => {
                            let Some(partner_key) =
                                key_of_operand(arena, arena.inst(p).arg(1), 2, &load_epochs)
                            else {
                                continue;
                            };
                            key.extend(partner_key);
                        }
                    }
                }
                if let Some(&prev) = first_map.get(&key) {
                    if arena.inst(prev).flags_raw() == inst.flags_raw() {
                        sources.entry(inst_ref).or_insert([None, None])[operand] = Some(prev);
                    }
                } else {
                    first_map.insert(key, inst_ref);
                }
            }
        }
    }
    sources
}

pub fn hmma_emission_order_holds(
    program: &Program,
    chained_results: &HashSet<InstRef>,
    pairs: &HashMap<InstRef, InstRef>,
    operand_sources: &HashMap<InstRef, [Option<InstRef>; 2]>,
) -> bool {
    let arena = &program.arena;
    let seconds: HashSet<InstRef> = pairs.values().copied().collect();
    let mut emitted: HashSet<InstRef> = HashSet::new();
    for node in &program.syntax_list {
        let AbstractSyntaxNode::Block(block) = *node else {
            continue;
        };
        for inst_ref in arena.block_iter(block) {
            if arena.inst(inst_ref).opcode() != Opcode::TensorMulAdd {
                continue;
            }
            if seconds.contains(&inst_ref) {
                if !emitted.contains(&inst_ref) {
                    return false;
                }
                continue;
            }
            if let Some(source) = chained_accumulator_source(arena, inst_ref)
                && chained_results.contains(&source)
                && !emitted.contains(&source)
            {
                return false;
            }
            if let Some(&srcs) = operand_sources.get(&inst_ref) {
                for src in srcs.into_iter().flatten() {
                    if !emitted.contains(&src) {
                        return false;
                    }
                }
            }
            emitted.insert(inst_ref);
            if let Some(&partner) = pairs.get(&inst_ref) {
                emitted.insert(partner);
            }
        }
    }
    true
}

fn can_round_half_natively(profile: &Profile, info: &Info) -> bool {
    if !profile.support_float_controls
        || profile.has_broken_fp16_float_controls
        || !profile.support_fp16_rounding_rte
        || !profile.support_fp16_denorm_preserve
        || !profile.fp16_float_controls_independent_of_fp32
        || info.uses_fp16_denorms_flush
    {
        return false;
    }
    if profile.support_separate_denorm_behavior && profile.support_separate_rounding_mode {
        return true;
    }
    profile.fp16_float_controls_shared_with_fp64
        && profile.support_fp64_rounding_rte
        && profile.support_fp64_denorm_preserve
}

fn has_uniform_matrix_calls(program: &Program) -> bool {
    let mut last_call_idx: Option<usize> = None;
    for (idx, node) in program.syntax_list.iter().enumerate() {
        if let AbstractSyntaxNode::Block(block) = *node {
            for inst_ref in program.arena.block_iter(block) {
                if program.arena.inst(inst_ref).opcode() == Opcode::TensorMulAdd {
                    last_call_idx = Some(idx);
                }
            }
        }
    }
    let Some(last_idx) = last_call_idx else {
        return false;
    };
    let mut nesting = 0u32;
    for (idx, node) in program.syntax_list.iter().enumerate() {
        match *node {
            AbstractSyntaxNode::Block(block) => {
                if nesting != 0 {
                    for inst_ref in program.arena.block_iter(block) {
                        if program.arena.inst(inst_ref).opcode() == Opcode::TensorMulAdd {
                            return false;
                        }
                    }
                }
                if idx == last_idx {
                    return nesting == 0;
                }
            }
            AbstractSyntaxNode::If { .. } => nesting += 1,
            AbstractSyntaxNode::EndIf { .. } => {
                if nesting == 0 {
                    return false;
                }
                nesting -= 1;
            }
            _ => return false,
        }
    }
    false
}

fn uses_staged_software_hmma(ctx: &EmitContext<'_>, program: &Program) -> bool {
    if !ctx.profile.software_hmma_through_shared_memory
        || program.stage != Stage::Compute
        || ctx.profile.max_subgroup_size != GUEST_WARP_LANES
        || ctx.uses_explicit_workgroup_layout
        || program.workgroup_size[0] == 0
        || !program.workgroup_size[0].is_multiple_of(GUEST_WARP_LANES)
    {
        return false;
    }
    let invocations =
        program.workgroup_size[0] * program.workgroup_size[1] * program.workgroup_size[2];
    let stage_bytes = (invocations / GUEST_WARP_LANES) * STAGED_VECTORS_PER_WARP * 16;
    if ctx.profile.max_compute_shared_memory_size != 0
        && program.shared_memory_size + stage_bytes > ctx.profile.max_compute_shared_memory_size
    {
        return false;
    }
    has_uniform_matrix_calls(program)
}

fn define_software_hmma_stage(ctx: &mut EmitContext<'_>, program: &Program) {
    let invocations =
        program.workgroup_size[0] * program.workgroup_size[1] * program.workgroup_size[2];
    let u32_4 = ctx.u32[4];
    let len = ctx.const_u32((invocations / GUEST_WARP_LANES) * STAGED_VECTORS_PER_WARP);
    let array = ctx.type_array(u32_4, len);
    let wg_ptr = ctx.type_pointer(spv::StorageClass::Workgroup, array);
    ctx.software_hmma_stage = ctx.add_global_variable(wg_ptr, spv::StorageClass::Workgroup, None);
    let stage_id = ctx.software_hmma_stage;
    ctx.name(stage_id, "hmma_stage");
    if ctx.profile.supported_spirv >= 0x0001_0400 {
        ctx.interfaces.push(stage_id);
    }
    let u32_1 = ctx.u32[1];
    let input_u32 = ctx.type_pointer(spv::StorageClass::Input, u32_1);
    ctx.tensor_subgroup_id = ctx.add_global_variable(input_u32, spv::StorageClass::Input, None);
    let sg_id = ctx.tensor_subgroup_id;
    ctx.decorate(sg_id, spv::Decoration::BuiltIn, &[spv::BuiltIn::SubgroupId as u32]);
    ctx.interfaces.push(sg_id);
}

pub fn define_software_matrix_functions(ctx: &mut EmitContext<'_>, program: &Program) {
    if ctx.tensor_scratch_word.is_some() {
        let u32_1 = ctx.u32[1];
        let spv_ver = ctx.profile.supported_spirv;
        ctx.cooperative_hmma = Some(if ctx.profile.support_cooperative_hmma_8x8x8 {
            define_cooperative_hmma_tile_types(&mut ctx.module, u32_1, spv_ver)
        } else {
            let rows = if ctx.profile.support_cooperative_hmma_16x16x16 { 16 } else { 8 };
            define_cooperative_hmma_types(&mut ctx.module, u32_1, rows, 16, spv_ver)
        });
        ctx.tensor_scratch_warps =
            program.workgroup_size[0] * program.workgroup_size[1] * program.workgroup_size[2]
                / GUEST_WARP_LANES;
        ctx.add_capability(spv::Capability::GroupNonUniform);
        let input_u32 = ctx.type_pointer(spv::StorageClass::Input, u32_1);
        ctx.tensor_subgroup_id = ctx.add_global_variable(input_u32, spv::StorageClass::Input, None);
        let sg_id = ctx.tensor_subgroup_id;
        ctx.decorate(sg_id, spv::Decoration::BuiltIn, &[spv::BuiltIn::SubgroupId as u32]);
        ctx.interfaces.push(sg_id);
        return;
    }

    if uses_cooperative_hmma(ctx.profile, program) {
        let u32_1 = ctx.u32[1];
        let spv_ver = ctx.profile.supported_spirv;
        ctx.cooperative_hmma =
            Some(define_cooperative_hmma_types(&mut ctx.module, u32_1, 16, 8, spv_ver));
    }

    let mut needed = [false; 2];
    for &block in &program.post_order_blocks {
        for inst_ref in program.arena.block_iter(block) {
            let inst = program.arena.inst(inst_ref);
            if inst.opcode() != Opcode::TensorMulAdd || inst.flags_raw() == 0 {
                continue;
            }
            let depth = inst.flags_raw();
            if depth != 8 && depth != 16 {
                throw_logic_error("Invalid software HMMA depth");
            }
            if ctx.cooperative_hmma.is_some() {
                continue;
            }
            needed[usize::from(depth == 16)] = true;
        }
    }

    let staged = (needed[0] || needed[1]) && uses_staged_software_hmma(ctx, program);
    if staged {
        define_software_hmma_stage(ctx, program);
    }

    for (variant, &is_needed) in needed.iter().enumerate() {
        if !is_needed {
            continue;
        }
        ctx.add_capability(spv::Capability::GroupNonUniform);
        if !staged {
            ctx.add_capability(spv::Capability::GroupNonUniformShuffle);
            if !ctx.supports_subgroups() || ctx.profile.has_broken_spirv_subgroup_shuffle {
                throw_not_implemented("Software HMMA requires subgroup shuffle support");
            }
        } else if !ctx.supports_subgroups() {
            throw_not_implemented("Software HMMA requires subgroup support");
        }

        let u32_1 = ctx.u32[1];
        let u32_2 = ctx.u32[2];
        let u32_4 = ctx.u32[4];
        let f32_1 = ctx.f32[1];
        let f32_2 = ctx.f32[2];
        let u1 = ctx.u1;
        ctx.native_half_rounding = can_round_half_natively(ctx.profile, &program.info);
        let f16_ty = if ctx.native_half_rounding {
            ctx.add_capability(spv::Capability::Float16);
            ctx.type_float(16)
        } else {
            Id::INVALID
        };

        let fn_ty = ctx.type_function(u32_2, &[u32_4, u32_2, u32_2]);
        let func = ctx.op_function(u32_2, spv::function_control::DONT_INLINE, fn_ty);
        ctx.software_matrix_functions[variant] = func;
        let matrix_a = ctx.op_function_parameter(u32_4);
        let matrix_b = ctx.op_function_parameter(u32_2);
        let matrix_c = ctx.op_function_parameter(u32_2);
        ctx.add_new_label();

        let fn_u32_ptr = ctx.type_pointer(spv::StorageClass::Function, u32_1);
        let fn_f32_ptr = ctx.type_pointer(spv::StorageClass::Function, f32_1);
        let counter = ctx.add_local_variable(fn_u32_ptr, spv::StorageClass::Function, None);
        let mut accumulators = [Id::INVALID; 4];
        for acc in &mut accumulators {
            *acc = ctx.add_local_variable(fn_f32_ptr, spv::StorageClass::Function, None);
        }

        let mut inputs = [Id::INVALID; 8];
        for i in 0..4u32 {
            inputs[i as usize] = ctx.op_composite_extract(u32_1, matrix_a, &[i]);
        }
        for i in 0..2u32 {
            inputs[4 + i as usize] = ctx.op_composite_extract(u32_1, matrix_b, &[i]);
            inputs[6 + i as usize] = ctx.op_composite_extract(u32_1, matrix_c, &[i]);
        }
        for row in 0..2 {
            let unpacked = ctx.op_unpack_half_2x16(f32_2, inputs[6 + row]);
            for col in 0..2 {
                let comp = ctx.op_composite_extract(f32_1, unpacked, &[col as u32]);
                ctx.op_store(accumulators[row * 2 + col], comp, &[]);
            }
        }
        let zero = ctx.const_u32(0);
        ctx.op_store(counter, zero, &[]);

        let sg_local_var = ctx.subgroup_local_invocation_id;
        let lane = ctx.op_load(u32_1, sg_local_var, &[]);
        let c_not31 = ctx.const_u32(!31u32);
        let c28 = ctx.const_u32(28);
        let c3 = ctx.const_u32(3);
        let warp_base = ctx.op_bitwise_and(u32_1, lane, c_not31);
        let row_base = ctx.op_bitwise_and(u32_1, lane, c28);
        let lane_and3 = ctx.op_bitwise_and(u32_1, lane, c3);
        let col_base = ctx.op_shift_left_logical(u32_1, lane_and3, c3);
        let a_base = ctx.op_i_add(u32_1, warp_base, row_base);
        let b_base = ctx.op_i_add(u32_1, warp_base, col_base);

        let mut stage_rows = [Id::INVALID; 2];
        let mut stage_columns = [Id::INVALID; 2];
        let stage_u32 = if staged {
            ctx.type_pointer(spv::StorageClass::Workgroup, u32_1)
        } else {
            Id::INVALID
        };
        let stage_u32x4 = if staged {
            ctx.type_pointer(spv::StorageClass::Workgroup, u32_4)
        } else {
            Id::INVALID
        };
        if staged {
            let c1 = ctx.const_u32(1);
            let c2 = ctx.const_u32(2);
            let c16 = ctx.const_u32(16);
            let g = ctx.op_shift_right_logical(u32_1, row_base, c2);
            let t = ctx.op_bitwise_and(u32_1, lane, c3);
            let warps =
                program.workgroup_size[0] * program.workgroup_size[1] * program.workgroup_size[2]
                    / GUEST_WARP_LANES;
            let sg_var = ctx.tensor_subgroup_id;
            let raw_sg = ctx.op_load(u32_1, sg_var, &[]);
            let max_warp = ctx.const_u32(warps - 1);
            let warp = ctx.op_u_min(u32_1, raw_sg, max_warp);
            let sv_c = ctx.const_u32(STAGED_VECTORS_PER_WARP);
            let base = ctx.op_i_mul(u32_1, warp, sv_c);
            let g_shl1 = ctx.op_shift_left_logical(u32_1, g, c1);
            stage_rows[0] = ctx.op_i_add(u32_1, base, g_shl1);
            stage_rows[1] = ctx.op_i_add(u32_1, stage_rows[0], c16);
            let sc_c = ctx.const_u32(STAGED_COLUMNS_VECTOR);
            let col_start = ctx.op_i_add(u32_1, base, sc_c);
            let t_shl2 = ctx.op_shift_left_logical(u32_1, t, c2);
            stage_columns[0] = ctx.op_i_add(u32_1, col_start, t_shl2);
            stage_columns[1] = ctx.op_i_add(u32_1, stage_columns[0], c2);
            let own_column = ctx.op_i_add(u32_1, stage_rows[0], sc_c);
            let sr0_p1 = ctx.op_i_add(u32_1, stage_rows[0], c1);
            let sr1_p1 = ctx.op_i_add(u32_1, stage_rows[1], c1);
            let oc_p1 = ctx.op_i_add(u32_1, own_column, c1);
            let stores = [
                (stage_rows[0], inputs[0]),
                (stage_rows[1], inputs[1]),
                (sr0_p1, inputs[2]),
                (sr1_p1, inputs[3]),
                (own_column, inputs[4]),
                (oc_p1, inputs[5]),
            ];
            let stage_arr = ctx.software_hmma_stage;
            for (vector, value) in stores {
                let ptr = ctx.op_access_chain(stage_u32, stage_arr, &[vector, t]);
                ctx.store_shared(ptr, value);
            }
            subgroup_barrier(ctx);
        }

        let round_half = |ctx: &mut EmitContext<'_>, value: Id| {
            if ctx.native_half_rounding {
                let half = ctx.op_f_convert(f16_ty, value);
                ctx.decorate(half, spv::Decoration::NoContraction, &[]);
                let widened = ctx.op_f_convert(f32_1, half);
                ctx.decorate(widened, spv::Decoration::NoContraction, &[]);
                return widened;
            }
            let bits = ctx.op_bitcast(u32_1, value);
            let c_abs = ctx.const_u32(0x7fff_ffff);
            let magnitude = ctx.op_bitwise_and(u32_1, bits, c_abs);
            let c13 = ctx.const_u32(13);
            let c1 = ctx.const_u32(1);
            let shifted = ctx.op_shift_right_logical(u32_1, magnitude, c13);
            let tie = ctx.op_bitwise_and(u32_1, shifted, c1);
            let c_fff = ctx.const_u32(0x0fff);
            let c_mask = ctx.const_u32(!0x1fffu32);
            let m_add = ctx.op_i_add(u32_1, magnitude, c_fff);
            let m_tie = ctx.op_i_add(u32_1, m_add, tie);
            let rounded = ctx.op_bitwise_and(u32_1, m_tie, c_mask);
            let c_ovf = ctx.const_u32(0x4780_0000);
            let c_inf = ctx.const_u32(0x7f80_0000);
            let is_ovf = ctx.op_u_greater_than_equal(u1, rounded, c_ovf);
            let normal = ctx.op_select(u32_1, is_ovf, c_inf, rounded);
            let mag_f = ctx.op_bitcast(f32_1, magnitude);
            let scale_up = ctx.const_f32(16_777_216.0);
            let scaled = ctx.op_f_mul(f32_1, mag_f, scale_up);
            let r_even = ctx.op_round_even(f32_1, scaled);
            let scale_dn = ctx.const_f32(f32::from_bits(0x3380_0000)); // 2^-24
            let sub_f = ctx.op_f_mul(f32_1, r_even, scale_dn);
            let subnormal = ctx.op_bitcast(u32_1, sub_f);
            let c_min_norm = ctx.const_u32(0x3880_0000);
            let is_norm = ctx.op_u_greater_than_equal(u1, magnitude, c_min_norm);
            let finite = ctx.op_select(u32_1, is_norm, normal, subnormal);
            let is_inf_nan = ctx.op_u_greater_than_equal(u1, magnitude, c_inf);
            let result = ctx.op_select(u32_1, is_inf_nan, magnitude, finite);
            let c_sign = ctx.const_u32(0x8000_0000);
            let sign = ctx.op_bitwise_and(u32_1, bits, c_sign);
            let signed_res = ctx.op_bitwise_or(u32_1, result, sign);
            ctx.op_bitcast(f32_1, signed_res)
        };

        let emit_group = |ctx: &mut EmitContext<'_>,
                          pick: &mut dyn FnMut(&mut EmitContext<'_>, Id, Id) -> Id,
                          group: Id| {
            let mut rows = [Id::INVALID; 2];
            let mut columns = [Id::INVALID; 2];
            if staged {
                let stage_arr = ctx.software_hmma_stage;
                for i in 0..2 {
                    let r_idx = ctx.op_i_add(u32_1, stage_rows[i], group);
                    let r_ptr = ctx.op_access_chain(stage_u32x4, stage_arr, &[r_idx]);
                    rows[i] = ctx.load_shared(u32_4, r_ptr);
                    let c_idx = ctx.op_i_add(u32_1, stage_columns[i], group);
                    let c_ptr = ctx.op_access_chain(stage_u32x4, stage_arr, &[c_idx]);
                    columns[i] = ctx.load_shared(u32_4, c_ptr);
                }
            }
            for component in 0..4u32 {
                let b_val = if staged { Id::INVALID } else { pick(ctx, inputs[4], inputs[5]) };
                let mut bs = [Id::INVALID; 2];
                for (col, bs_slot) in bs.iter_mut().enumerate() {
                    let raw = if staged {
                        ctx.op_composite_extract(u32_1, columns[col], &[component])
                    } else {
                        let scope3 = ctx.const_u32(3);
                        let off = ctx.const_u32(component + (col as u32) * 4);
                        let lane_id = ctx.op_i_add(u32_1, b_base, off);
                        ctx.op_group_non_uniform_shuffle(u32_1, scope3, b_val, lane_id)
                    };
                    *bs_slot = ctx.op_unpack_half_2x16(f32_2, raw);
                }
                for (row, &r_vec) in rows.iter().enumerate() {
                    let raw_a = if staged {
                        ctx.op_composite_extract(u32_1, r_vec, &[component])
                    } else {
                        let a_val = pick(ctx, inputs[row], inputs[row + 2]);
                        let scope3 = ctx.const_u32(3);
                        let comp_c = ctx.const_u32(component);
                        let lane_id = ctx.op_i_add(u32_1, a_base, comp_c);
                        ctx.op_group_non_uniform_shuffle(u32_1, scope3, a_val, lane_id)
                    };
                    let as_vec = ctx.op_unpack_half_2x16(f32_2, raw_a);
                    for (col, &b_vec) in bs.iter().enumerate() {
                        let mut value = ctx.op_load(f32_1, accumulators[row * 2 + col], &[]);
                        for half in 0..2u32 {
                            let ah = ctx.op_composite_extract(f32_1, as_vec, &[half]);
                            let bh = ctx.op_composite_extract(f32_1, b_vec, &[half]);
                            value = ctx.op_fma(f32_1, ah, bh, value);
                            ctx.decorate(value, spv::Decoration::NoContraction, &[]);
                        }
                        ctx.op_store(accumulators[row * 2 + col], value, &[]);
                    }
                }
            }
            for &acc in &accumulators {
                let loaded = ctx.op_load(f32_1, acc, &[]);
                let rounded = round_half(ctx, loaded);
                ctx.op_store(acc, rounded, &[]);
            }
        };

        if variant == 0 {
            let g0 = ctx.const_u32(0);
            emit_group(ctx, &mut |_c, low, _high| low, g0);
        } else {
            let header = ctx.op_label();
            let body = ctx.op_label();
            let next = ctx.op_label();
            let end = ctx.op_label();
            ctx.op_branch(header);
            ctx.add_label(header);
            let group = ctx.op_load(u32_1, counter, &[]);
            let two = ctx.const_u32(2);
            let more = ctx.op_u_less_than(u1, group, two);
            ctx.op_loop_merge(end, next, spv::loop_control::DONT_UNROLL, &[]);
            ctx.op_branch_conditional(more, body, end);
            ctx.add_label(body);
            let one = ctx.const_u32(1);
            let upper = ctx.op_i_equal(u1, group, one);
            emit_group(ctx, &mut |c, low, high| c.op_select(u32_1, upper, high, low), group);
            ctx.op_branch(next);
            ctx.add_label(next);
            let inc = ctx.op_i_add(u32_1, group, one);
            ctx.op_store(counter, inc, &[]);
            ctx.op_branch(header);
            ctx.add_label(end);
        }

        if staged {
            subgroup_barrier(ctx);
        }

        let mut packed = [Id::INVALID; 2];
        for (row, p_slot) in packed.iter_mut().enumerate() {
            let a0 = ctx.op_load(f32_1, accumulators[row * 2], &[]);
            let a1 = ctx.op_load(f32_1, accumulators[row * 2 + 1], &[]);
            let pair = ctx.op_composite_construct(f32_2, &[a0, a1]);
            *p_slot = ctx.op_pack_half_2x16(u32_1, pair);
        }
        let ret = ctx.op_composite_construct(u32_2, &packed);
        ctx.op_return_value(ret);
        ctx.op_function_end();
    }
}

pub fn emit_tensor_mul_add(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
    c: Id,
) -> Id {
    let depth = arena.inst(inst).flags_raw();
    if depth != 8 && depth != 16 {
        throw_not_implemented("Unsupported matrix multiply depth");
    }
    if let (Some(scratch_word), Some(types)) = (ctx.tensor_scratch_word, ctx.cooperative_hmma) {
        if valid_id(types.matrix_f32) {
            let u32_1 = ctx.u32[1];
            let u32_2 = ctx.u32[2];
            let sg_local_var = ctx.subgroup_local_invocation_id;
            let raw_lane = ctx.op_load(u32_1, sg_local_var, &[]);
            let mask31 = ctx.const_u32(31);
            let lane = ctx.op_bitwise_and(u32_1, raw_lane, mask31);
            let sg_var = ctx.tensor_subgroup_id;
            let raw_sg = ctx.op_load(u32_1, sg_var, &[]);
            let max_warp = ctx.const_u32(ctx.tensor_scratch_warps - 1);
            let warp = ctx.op_u_min(u32_1, raw_sg, max_warp);
            let tsw_c = ctx.const_u32(TILE_SCRATCH_WORDS);
            let w_off = ctx.op_i_mul(u32_1, warp, tsw_c);
            let sw_c = ctx.const_u32(scratch_word);
            let base = ctx.op_i_add(u32_1, sw_c, w_off);
            let explicit_wg = ctx.uses_explicit_workgroup_layout;
            let ptr_ty = ctx.shared_u32;
            let mem = ctx.shared_memory_u32;
            let zero = ctx.u32_zero_value;
            return emit_cooperative_tile_mul_add(
                &mut ctx.module,
                &types,
                u32_1,
                u32_2,
                lane,
                base,
                |module, index| {
                    if explicit_wg {
                        module.op_access_chain(ptr_ty, mem, &[zero, index])
                    } else {
                        module.op_access_chain(ptr_ty, mem, &[index])
                    }
                },
                a,
                b,
                c,
            );
        }
        return emit_cooperative_tensor_mul_add(ctx, arena, types, scratch_word, inst, a, b, c);
    }
    if let Some(types) = ctx.cooperative_hmma {
        let u32_1 = ctx.u32[1];
        let u32_2 = ctx.u32[2];
        return emit_cooperative_hmma(&mut ctx.module, &types, u32_1, u32_2, a, b, c, depth);
    }
    let func = ctx.software_matrix_functions[usize::from(depth == 16)];
    if !valid_id(func) {
        throw_logic_error("HMMA without a software matrix function");
    }
    let u32_2 = ctx.u32[2];
    ctx.op_function_call(u32_2, func, &[a, b, c])
}

/// Emits a one-warp compute self-test shader verifying the driver's 16x8x16 cooperative matrix
/// register layout.
#[must_use]
pub fn emit_cooperative_hmma_test(spirv_version: u32) -> Vec<u32> {
    let mut module = Module::new(spirv_version);
    module.add_capability(spv::Capability::Shader);
    module.add_capability(spv::Capability::GroupNonUniform);

    let void_type = module.type_void();
    let u32_type = module.type_uint(32);
    let u32x2_type = module.type_vector(u32_type, 2);
    let u32x4_type = module.type_vector(u32_type, 4);
    let types = define_cooperative_hmma_types(&mut module, u32_type, 16, 8, spirv_version);

    let words_type = module.type_runtime_array(u32_type);
    module.decorate(words_type, spv::Decoration::ArrayStride, &[4]);
    let block_type = module.type_struct(&[words_type]);
    module.decorate(block_type, spv::Decoration::Block, &[]);
    module.member_decorate(block_type, 0, spv::Decoration::Offset, &[0]);
    let buf_ptr_ty = module.type_pointer(spv::StorageClass::StorageBuffer, block_type);
    let buffer = module.add_global_variable(buf_ptr_ty, spv::StorageClass::StorageBuffer, None);
    module.decorate(buffer, spv::Decoration::DescriptorSet, &[0]);
    module.decorate(buffer, spv::Decoration::Binding, &[0]);
    let in_u32_ty = module.type_pointer(spv::StorageClass::Input, u32_type);
    let lane_variable = module.add_global_variable(in_u32_ty, spv::StorageClass::Input, None);
    module.decorate(
        lane_variable,
        spv::Decoration::BuiltIn,
        &[spv::BuiltIn::SubgroupLocalInvocationId as u32],
    );
    let word_pointer = module.type_pointer(spv::StorageClass::StorageBuffer, u32_type);
    let zero = module.constant(u32_type, 0u32);

    let main_fn_ty = module.type_function(void_type, &[]);
    let main = module.op_function(void_type, spv::function_control::MASK_NONE, main_fn_ty);
    module.add_new_label();
    let lane = module.op_load(u32_type, lane_variable, &[]);
    let stride = module.constant(u32_type, COOPERATIVE_HMMA_TEST_LANE_WORDS);
    let base = module.op_i_mul(u32_type, lane, stride);
    let word_at = |module: &mut Module, index: u32| {
        let idx_c = module.constant(u32_type, index);
        let off = module.op_i_add(u32_type, base, idx_c);
        module.op_access_chain(word_pointer, buffer, &[zero, off])
    };
    let load = |module: &mut Module, index: u32| {
        let ptr = word_at(module, index);
        module.op_load(u32_type, ptr, &[])
    };
    let a0 = load(&mut module, 0);
    let a1 = load(&mut module, 1);
    let a2 = load(&mut module, 2);
    let a3 = load(&mut module, 3);
    let b0 = load(&mut module, 4);
    let b1 = load(&mut module, 5);
    let c0 = load(&mut module, 6);
    let c1 = load(&mut module, 7);
    let a = module.op_composite_construct(u32x4_type, &[a0, a1, a2, a3]);
    let b = module.op_composite_construct(u32x2_type, &[b0, b1]);
    let c = module.op_composite_construct(u32x2_type, &[c0, c1]);
    let d = emit_cooperative_hmma(&mut module, &types, u32_type, u32x2_type, a, b, c, 16);
    let d0 = module.op_composite_extract(u32_type, d, &[0]);
    let d1 = module.op_composite_extract(u32_type, d, &[1]);
    let w8 = word_at(&mut module, 8);
    let w9 = word_at(&mut module, 9);
    module.op_store(w8, d0, &[]);
    module.op_store(w9, d1, &[]);
    module.op_return();
    module.op_function_end();

    let mut interfaces = vec![lane_variable];
    if spirv_version >= 0x0001_0400 {
        interfaces.push(buffer);
    }
    module.add_entry_point(spv::ExecutionModel::GLCompute, main, "main", &interfaces);
    module.add_execution_mode(main, spv::ExecutionMode::LocalSize, &[GUEST_WARP_LANES, 1, 1]);
    module.assemble()
}

/// Emits a one-warp-per-workgroup compute self-test shader verifying the 8x8x8 cooperative matrix
/// tile lowering.
#[must_use]
pub fn emit_cooperative_hmma_tile_test(spirv_version: u32) -> Vec<u32> {
    let mut module = Module::new(spirv_version);
    module.add_capability(spv::Capability::Shader);
    module.add_capability(spv::Capability::GroupNonUniform);

    let void_type = module.type_void();
    let u32_type = module.type_uint(32);
    let u32x2_type = module.type_vector(u32_type, 2);
    let u32x3_type = module.type_vector(u32_type, 3);
    let u32x4_type = module.type_vector(u32_type, 4);
    let types = define_cooperative_hmma_tile_types(&mut module, u32_type, spirv_version);

    let words_type = module.type_runtime_array(u32_type);
    module.decorate(words_type, spv::Decoration::ArrayStride, &[4]);
    let block_type = module.type_struct(&[words_type]);
    module.decorate(block_type, spv::Decoration::Block, &[]);
    module.member_decorate(block_type, 0, spv::Decoration::Offset, &[0]);
    let buf_ptr_ty = module.type_pointer(spv::StorageClass::StorageBuffer, block_type);
    let buffer = module.add_global_variable(buf_ptr_ty, spv::StorageClass::StorageBuffer, None);
    module.decorate(buffer, spv::Decoration::DescriptorSet, &[0]);
    module.decorate(buffer, spv::Decoration::Binding, &[0]);

    let scratch_len = module.constant(u32_type, TILE_SCRATCH_WORDS);
    let scratch_type = module.type_array(u32_type, scratch_len);
    let scratch_arr_ptr = module.type_pointer(spv::StorageClass::Workgroup, scratch_type);
    let scratch_variable =
        module.add_global_variable(scratch_arr_ptr, spv::StorageClass::Workgroup, None);
    let in_u32_ty = module.type_pointer(spv::StorageClass::Input, u32_type);
    let lane_variable = module.add_global_variable(in_u32_ty, spv::StorageClass::Input, None);
    module.decorate(
        lane_variable,
        spv::Decoration::BuiltIn,
        &[spv::BuiltIn::SubgroupLocalInvocationId as u32],
    );
    let in_u32x3_ty = module.type_pointer(spv::StorageClass::Input, u32x3_type);
    let workgroup_variable =
        module.add_global_variable(in_u32x3_ty, spv::StorageClass::Input, None);
    module.decorate(
        workgroup_variable,
        spv::Decoration::BuiltIn,
        &[spv::BuiltIn::WorkgroupId as u32],
    );
    let word_pointer = module.type_pointer(spv::StorageClass::StorageBuffer, u32_type);
    let scratch_pointer = module.type_pointer(spv::StorageClass::Workgroup, u32_type);
    let zero = module.constant(u32_type, 0u32);

    let main_fn_ty = module.type_function(void_type, &[]);
    let main = module.op_function(void_type, spv::function_control::MASK_NONE, main_fn_ty);
    module.add_new_label();
    let lane = module.op_load(u32_type, lane_variable, &[]);
    let wg_vec = module.op_load(u32x3_type, workgroup_variable, &[]);
    let warp = module.op_composite_extract(u32_type, wg_vec, &[0]);
    let c32 = module.constant(u32_type, 32u32);
    let warp_off = module.op_i_mul(u32_type, warp, c32);
    let global_lane = module.op_i_add(u32_type, warp_off, lane);
    let stride = module.constant(u32_type, COOPERATIVE_HMMA_TEST_LANE_WORDS);
    let base = module.op_i_mul(u32_type, global_lane, stride);

    let word_at = |module: &mut Module, index: u32| {
        let idx_c = module.constant(u32_type, index);
        let off = module.op_i_add(u32_type, base, idx_c);
        module.op_access_chain(word_pointer, buffer, &[zero, off])
    };
    let load = |module: &mut Module, index: u32| {
        let ptr = word_at(module, index);
        module.op_load(u32_type, ptr, &[])
    };
    let a0 = load(&mut module, 0);
    let a1 = load(&mut module, 1);
    let a2 = load(&mut module, 2);
    let a3 = load(&mut module, 3);
    let b0 = load(&mut module, 4);
    let b1 = load(&mut module, 5);
    let c0 = load(&mut module, 6);
    let c1 = load(&mut module, 7);
    let a = module.op_composite_construct(u32x4_type, &[a0, a1, a2, a3]);
    let b = module.op_composite_construct(u32x2_type, &[b0, b1]);
    let c = module.op_composite_construct(u32x2_type, &[c0, c1]);
    let d = emit_cooperative_tile_mul_add(
        &mut module,
        &types,
        u32_type,
        u32x2_type,
        lane,
        zero,
        |m, index| m.op_access_chain(scratch_pointer, scratch_variable, &[index]),
        a,
        b,
        c,
    );
    let d0 = module.op_composite_extract(u32_type, d, &[0]);
    let d1 = module.op_composite_extract(u32_type, d, &[1]);
    let w8 = word_at(&mut module, 8);
    let w9 = word_at(&mut module, 9);
    module.op_store(w8, d0, &[]);
    module.op_store(w9, d1, &[]);
    module.op_return();
    module.op_function_end();

    let mut interfaces = vec![lane_variable, workgroup_variable];
    if spirv_version >= 0x0001_0400 {
        interfaces.push(buffer);
        interfaces.push(scratch_variable);
    }
    module.add_entry_point(spv::ExecutionModel::GLCompute, main, "main", &interfaces);
    module.add_execution_mode(main, spv::ExecutionMode::LocalSize, &[GUEST_WARP_LANES, 1, 1]);
    module.assemble()
}
