//! Texture and storage image descriptor resolution, handle-program emission, and array limiting
//! (ported 1:1 from the upstream reference `ir_opt/texture_pass.cpp`).

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};

use crate::byte_addressed_image::is_byte_addressed_32bit_color_format;
use crate::environment::{CbufWordKey, ConstBufferAddr, Environment, HandleKey};
use crate::exception::{throw_invalid_argument, throw_not_implemented};
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::breadth_first_search::breadth_first_search;
use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::modifiers::FpControl;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::ty::Type;
use crate::frontend::ir::value::{BlockRef, Inst, InstRef, U32, Value};
use crate::host_translate_info::HostTranslateInfo;
use crate::shader_info::{
    HandleOp, ImageBufferDescriptor, ImageBufferDescriptors, ImageDescriptor, ImageDescriptors,
    ImageFormat, Info, TextureBufferDescriptor, TextureBufferDescriptors, TextureDescriptor,
    TextureDescriptors, TexturePixelFormat, TextureType, num_descriptors,
};
use crate::stage::Stage;
use crate::typeless_read_format::typeless_read_format;

/// Descriptor index remapping produced by [`join_texture_info`] and consumed by
/// [`remap_texture_descriptors`].
#[derive(Debug, Clone, Default)]
pub struct JoinedDescriptors {
    pub texture_buffers: Vec<u32>,
    pub image_buffers: Vec<u32>,
    pub textures: Vec<u32>,
    pub images: Vec<u32>,
}

struct TextureInst {
    cbuf: ConstBufferAddr,
    inst: InstRef,
    block: BlockRef,
    /// The handle word reaches the handle only as the address of a load (see `reaches_outside_loads`).
    pointer_word: bool,
    sampled_as_2d: bool,
}

const DESCRIPTOR_SIZE: u32 = 8;
const DESCRIPTOR_SIZE_SHIFT: u32 = DESCRIPTOR_SIZE.trailing_zeros();
const DESCRIPTOR_MAX_COUNT: u32 = 1024;

/// Maximum nesting depth for `build_handle_program`.
/// Handles nest a few dozen levels at most; deeper chains abort the whole build cleanly
/// instead of risking stack overflow.
const MAX_HANDLE_DEPTH: i32 = 256;

/// Elements of the descriptor array of a handle read from a table at a per-invocation index word:
/// the table entries a draw binds, with larger indices clamped to the last element.
const HANDLE_TABLE_SIZE: u32 = 64;
/// Compute dispatches can index larger handle tables than graphics draws.
const COMPUTE_HANDLE_TABLE_SIZE: u32 = 512;

thread_local! {
    static TRACK_CALLS: Cell<u64> = const { Cell::new(0) };
}

fn conditional_header(arena: &IrArena, body: BlockRef) -> Option<BlockRef> {
    let body_block = arena.block(body);
    let predecessors = body_block.imm_predecessors();
    let successors = body_block.imm_successors();
    if predecessors.len() != 1 || successors.len() != 1 {
        return None;
    }
    let header = predecessors[0];
    let header_block = arena.block(header);
    let targets = header_block.imm_successors();
    if targets.len() != 2
        || targets[0] != body
        || targets[1] != successors[0]
        || arena.block(targets[1]).imm_predecessors().len() != 2
    {
        return None;
    }
    let back = header_block.back()?;
    if arena.inst(back).opcode() != Opcode::ConditionRef {
        return None;
    }
    Some(header)
}

fn condition(arena: &IrArena, mut value: Value) -> (Value, bool) {
    let mut negated = false;
    while let Some(inst_ref) = value.try_inst_recursive(arena) {
        let inst = arena.inst(inst_ref);
        if inst.opcode() == Opcode::LogicalNot {
            negated = !negated;
        } else if inst.opcode() != Opcode::ConditionRef {
            break;
        }
        value = inst.arg(0);
    }
    (value.resolve(arena), negated)
}

fn resolve_conditional_phi(arena: &IrArena, mut value: Value, block: BlockRef) -> Value {
    if !value.resolve(arena).is_phi(arena) {
        return value;
    }
    let Some(mut cur_block) = conditional_header(arena, block) else {
        return value;
    };
    let Some(back) = arena.block(cur_block).back() else {
        return value;
    };
    let (cond, negated) = condition(arena, arena.inst(back).arg(0));
    let mut visited: Vec<BlockRef> = Vec::with_capacity(16);
    while value.resolve(arena).is_phi(arena) && !visited.contains(&cur_block) {
        visited.push(cur_block);
        let phi_ref = value.inst_recursive(arena);
        let phi = arena.inst(phi_ref);
        let predecessors = arena.block(cur_block).imm_predecessors();
        if predecessors.len() == 1 {
            cur_block = predecessors[0];
            continue;
        }
        if predecessors.len() != 2 || phi.num_args() != 2 {
            break;
        }
        let mut body = predecessors[0];
        let mut header = conditional_header(arena, body);
        if header != Some(predecessors[1]) {
            body = predecessors[1];
            header = conditional_header(arena, body);
            if header != Some(predecessors[0]) {
                break;
            }
        }
        let Some(header_block) = header else {
            break;
        };
        let Some(header_back) = arena.block(header_block).back() else {
            break;
        };
        let (other_cond, other_negated) = condition(arena, arena.inst(header_back).arg(0));
        if cond == other_cond && (phi.phi_block(0) == header_block || phi.phi_block(0) == body) {
            let incoming = if negated == other_negated { body } else { header_block };
            value = phi.arg(if phi.phi_block(0) == incoming { 0 } else { 1 });
        }
        cur_block = header_block;
    }
    value
}

fn dynamic_descriptor_size_shift(arena: &IrArena, dynamic_offset: U32) -> u32 {
    let Some(inst_ref) = dynamic_offset.try_inst_recursive(arena) else {
        return DESCRIPTOR_SIZE_SHIFT;
    };
    let inst = arena.inst(inst_ref);
    if inst.opcode() != Opcode::ShiftLeftLogical32 {
        return DESCRIPTOR_SIZE_SHIFT;
    }
    let shift = inst.arg(1);
    if !shift.is_immediate(arena) {
        return DESCRIPTOR_SIZE_SHIFT;
    }
    let size_shift = shift.u32(arena);
    if (DESCRIPTOR_SIZE_SHIFT..31).contains(&size_shift) {
        size_shift
    } else {
        DESCRIPTOR_SIZE_SHIFT
    }
}

fn dynamic_descriptor_count(base_offset: u32, size_shift: u32, max_descriptors: u32) -> u32 {
    let descriptor_limit = 1u32.max(max_descriptors);
    let max_cbuf_bytes = 16u32.saturating_mul(descriptor_limit);
    if size_shift >= 31 || base_offset >= max_cbuf_bytes {
        return 1;
    }
    let stride = 1u32 << size_shift;
    let available = max_cbuf_bytes - base_offset;
    if available < DESCRIPTOR_SIZE {
        return 1;
    }
    let available_count = 1u32 + (available - DESCRIPTOR_SIZE) / stride;
    descriptor_limit.min(available_count)
}

// The elements a dynamic offset can select below the clamp to the last one: a bit index found by
// FLO (FindUMsb, or 31 minus it for FLO.SH) takes one of 32. Its -1 for no bit set is past any
// count, so it takes the last element as it does in a longer array.
fn dynamic_descriptor_index_limit(arena: &IrArena, dynamic_offset: U32, size_shift: u32) -> u32 {
    let Some(offset_ref) = dynamic_offset.try_inst_recursive(arena) else {
        return u32::MAX;
    };
    let offset = arena.inst(offset_ref);
    if offset.opcode() != Opcode::ShiftLeftLogical32
        || !offset.arg(1).is_immediate(arena)
        || offset.arg(1).u32(arena) != size_shift
    {
        return u32::MAX;
    }
    let is_bit_index = |value: Value| -> bool {
        let mut inst_ref = value.try_inst_recursive(arena);
        if let Some(r) = inst_ref {
            let inst = arena.inst(r);
            if inst.opcode() == Opcode::BitwiseXor32
                && inst.arg(1).is_immediate(arena)
                && inst.arg(1).u32(arena) == 31
            {
                inst_ref = inst.arg(0).try_inst_recursive(arena);
            }
        }
        inst_ref.is_some_and(|r| {
            matches!(arena.inst(r).opcode(), Opcode::FindUMsb32 | Opcode::FindSMsb32)
        })
    };
    let index = offset.arg(0);
    if let Some(select_ref) = index.try_inst_recursive(arena) {
        let select = arena.inst(select_ref);
        if select.opcode() == Opcode::SelectU32 {
            return if is_bit_index(select.arg(1)) && is_bit_index(select.arg(2)) {
                32
            } else {
                u32::MAX
            };
        }
    }
    if is_bit_index(index) { 32 } else { u32::MAX }
}

const fn is_texture_buffer_array(desc: &TextureBufferDescriptor) -> bool {
    desc.count > 1
}

// Whether a descriptor is an array, which the descriptor limits shrink. A texture the shader
// indexes stays one when they leave it a single element.
const fn is_texture_descriptor_array(desc: &TextureDescriptor) -> bool {
    desc.count > 1 || desc.is_descriptor_array
}

fn static_texture_buffer_count(descriptors: &[TextureBufferDescriptor]) -> u32 {
    descriptors.iter().map(|e| if is_texture_buffer_array(e) { 0 } else { e.count }).sum()
}

fn static_texture_descriptor_count(descriptors: &[TextureDescriptor]) -> u32 {
    descriptors.iter().map(|e| if is_texture_descriptor_array(e) { 0 } else { e.count }).sum()
}

fn dynamic_sampled_texture_cap(
    info: &Info,
    host_info: &HostTranslateInfo,
    dynamic_arrays: u32,
) -> u32 {
    let sampled_limit = 1u32.max(
        host_info
            .max_per_stage_descriptor_sampled_images
            .min(host_info.max_descriptor_set_sampled_images),
    );
    // A texture is a combined image sampler: it takes a sampler as well as a sampled image.
    let sampler_limit = 1u32.max(
        host_info.max_per_stage_descriptor_samplers.min(host_info.max_descriptor_set_samplers),
    );
    let resource_limit = 1u32.max(host_info.max_per_stage_resources);
    if let Some(sampled_cap) = {
        let sampler_static_count = static_texture_descriptor_count(&info.texture_descriptors);
        let sampled_static_count =
            static_texture_buffer_count(&info.texture_buffer_descriptors) + sampler_static_count;
        let sampled_budget = sampled_limit
            .saturating_sub(sampled_static_count)
            .min(sampler_limit.saturating_sub(sampler_static_count));
        sampled_budget.checked_div(dynamic_arrays)
    } {
        let sampler_static_count = static_texture_descriptor_count(&info.texture_descriptors);
        let sampled_static_count =
            static_texture_buffer_count(&info.texture_buffer_descriptors) + sampler_static_count;
        let resource_static_count = num_descriptors(&info.constant_buffer_descriptors)
            + num_descriptors(&info.storage_buffers_descriptors)
            + sampled_static_count
            + num_descriptors(&info.image_buffer_descriptors)
            + num_descriptors(&info.image_descriptors);
        let resource_budget = resource_limit.saturating_sub(resource_static_count);
        let resource_cap = resource_budget / dynamic_arrays;
        1u32.max(sampled_cap.min(resource_cap))
    } else {
        DESCRIPTOR_MAX_COUNT.min(sampled_limit).min(sampler_limit).min(resource_limit)
    }
}

// Whether opcode is an instruction past the texture pass reading a texture (or a texel buffer).
const fn is_sampled_image_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::ImageSampleImplicitLod
            | Opcode::ImageSampleExplicitLod
            | Opcode::ImageSampleDrefImplicitLod
            | Opcode::ImageSampleDrefExplicitLod
            | Opcode::ImageGather
            | Opcode::ImageGatherDref
            | Opcode::ImageFetch
            | Opcode::ImageQueryDimensions
            | Opcode::ImageQueryLod
            | Opcode::ImageGradient
    )
}

// Shrinks the texture arrays of a program to at most cap elements, clamping the element index of
// every instruction that reads an array it shrank, and merges the descriptors that the cut makes
// equal.
fn cap_texture_arrays(program: &mut Program, cap: u32) {
    let mut shrunk = vec![false; program.info.texture_descriptors.len()];
    let mut any_shrunk = false;
    for (index, desc) in program.info.texture_descriptors.iter_mut().enumerate() {
        if desc.count > cap {
            desc.count = cap;
            if cap == 1 {
                // One element has no stride: it takes a single texture's, which makes the array
                // equal to a descriptor of its texture the shader reads on its own.
                desc.size_shift = DESCRIPTOR_SIZE_SHIFT;
            }
            shrunk[index] = true;
            any_shrunk = true;
        }
    }
    let blocks = program.post_order_blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            let opcode = program.arena.inst(inst_ref).opcode();
            if is_sampled_image_opcode(opcode) {
                let flags = program.arena.inst(inst_ref).texture_inst_info();
                let desc_idx = flags.descriptor_index() as usize;
                let arg0 = program.arena.inst(inst_ref).arg(0);
                if flags.ty() != TextureType::Buffer
                    && !arg0.is_empty()
                    && desc_idx < shrunk.len()
                    && shrunk[desc_idx]
                {
                    let count = program.info.texture_descriptors[desc_idx].count;
                    if count == 1 {
                        program.arena.set_arg(inst_ref, 0, Value::Void);
                    } else {
                        let clamped = {
                            let mut ir = IREmitter::at(&mut program.arena, block, Some(inst_ref));
                            let max_idx = ir.imm32(count - 1);
                            ir.umin(arg0, max_idx)
                        };
                        program.arena.set_arg(inst_ref, 0, clamped);
                    }
                }
            }
            cur = next;
        }
    }
    if any_shrunk {
        merge_texture_descriptors(program);
    }
}

// The textures of a pipeline's stages. Each is a combined image sampler, which the descriptor set
// limits count as a sampler and as a sampled image (as they do a texel buffer).
struct PipelineTextures {
    /// Texture arrays, which can shrink.
    arrays: u32,
    /// Textures.
    samplers: u32,
    /// Textures and texel buffers.
    sampled_images: u32,
    /// Textures outside the arrays.
    fixed_samplers: u32,
    /// Sampled images outside the texture arrays.
    fixed_sampled_images: u32,
}

impl PipelineTextures {
    fn new(programs: &[&mut Program]) -> Self {
        let mut arrays = 0u32;
        let mut samplers = 0u32;
        let mut sampled_images = 0u32;
        let mut fixed_samplers = 0u32;
        let mut fixed_sampled_images = 0u32;
        for program in programs {
            for desc in &program.info.texture_descriptors {
                samplers += desc.count;
                if is_texture_descriptor_array(desc) {
                    arrays += 1;
                } else {
                    fixed_samplers += desc.count;
                }
            }
            let texel_buffers = num_descriptors(&program.info.texture_buffer_descriptors);
            sampled_images += texel_buffers;
            fixed_sampled_images += texel_buffers;
        }
        sampled_images += samplers;
        fixed_sampled_images += fixed_samplers;
        Self { arrays, samplers, sampled_images, fixed_samplers, fixed_sampled_images }
    }

    const fn fit(&self, host_info: &HostTranslateInfo) -> bool {
        self.samplers <= host_info.max_descriptor_set_samplers
            && self.sampled_images <= host_info.max_descriptor_set_sampled_images
    }
}

const fn indexed_instruction(inst: &Inst) -> Opcode {
    match inst.opcode() {
        Opcode::BindlessImageSampleImplicitLod | Opcode::BoundImageSampleImplicitLod => {
            Opcode::ImageSampleImplicitLod
        }
        Opcode::BoundImageSampleExplicitLod | Opcode::BindlessImageSampleExplicitLod => {
            Opcode::ImageSampleExplicitLod
        }
        Opcode::BoundImageSampleDrefImplicitLod | Opcode::BindlessImageSampleDrefImplicitLod => {
            Opcode::ImageSampleDrefImplicitLod
        }
        Opcode::BoundImageSampleDrefExplicitLod | Opcode::BindlessImageSampleDrefExplicitLod => {
            Opcode::ImageSampleDrefExplicitLod
        }
        Opcode::BindlessImageGather | Opcode::BoundImageGather => Opcode::ImageGather,
        Opcode::BindlessImageGatherDref | Opcode::BoundImageGatherDref => Opcode::ImageGatherDref,
        Opcode::BindlessImageFetch | Opcode::BoundImageFetch => Opcode::ImageFetch,
        Opcode::BoundImageQueryDimensions | Opcode::BindlessImageQueryDimensions => {
            Opcode::ImageQueryDimensions
        }
        Opcode::BoundImageQueryLod | Opcode::BindlessImageQueryLod => Opcode::ImageQueryLod,
        Opcode::BoundImageGradient | Opcode::BindlessImageGradient => Opcode::ImageGradient,
        Opcode::BoundImageRead | Opcode::BindlessImageRead => Opcode::ImageRead,
        Opcode::BoundImageWrite | Opcode::BindlessImageWrite => Opcode::ImageWrite,
        Opcode::BoundImageAtomicIAdd32 | Opcode::BindlessImageAtomicIAdd32 => {
            Opcode::ImageAtomicIAdd32
        }
        Opcode::BoundImageAtomicSMin32 | Opcode::BindlessImageAtomicSMin32 => {
            Opcode::ImageAtomicSMin32
        }
        Opcode::BoundImageAtomicUMin32 | Opcode::BindlessImageAtomicUMin32 => {
            Opcode::ImageAtomicUMin32
        }
        Opcode::BoundImageAtomicSMax32 | Opcode::BindlessImageAtomicSMax32 => {
            Opcode::ImageAtomicSMax32
        }
        Opcode::BoundImageAtomicUMax32 | Opcode::BindlessImageAtomicUMax32 => {
            Opcode::ImageAtomicUMax32
        }
        Opcode::BoundImageAtomicInc32 | Opcode::BindlessImageAtomicInc32 => {
            Opcode::ImageAtomicInc32
        }
        Opcode::BoundImageAtomicDec32 | Opcode::BindlessImageAtomicDec32 => {
            Opcode::ImageAtomicDec32
        }
        Opcode::BoundImageAtomicAnd32 | Opcode::BindlessImageAtomicAnd32 => {
            Opcode::ImageAtomicAnd32
        }
        Opcode::BoundImageAtomicOr32 | Opcode::BindlessImageAtomicOr32 => Opcode::ImageAtomicOr32,
        Opcode::BoundImageAtomicXor32 | Opcode::BindlessImageAtomicXor32 => {
            Opcode::ImageAtomicXor32
        }
        Opcode::BoundImageAtomicExchange32 | Opcode::BindlessImageAtomicExchange32 => {
            Opcode::ImageAtomicExchange32
        }
        _ => Opcode::Void,
    }
}

const fn is_storage_image_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::ImageRead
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
            | Opcode::ImageWrite
    )
}

// The size_shift of the descriptor of the handle at cbuf (see TextureDescriptor). The index of an
// array of handle program results is the element itself.
const fn descriptor_size_shift(cbuf: &ConstBufferAddr) -> u32 {
    if cbuf.count <= 1 {
        DESCRIPTOR_SIZE_SHIFT
    } else if cbuf.handle_program != u32::MAX {
        0
    } else {
        cbuf.size_shift
    }
}

fn dynamic_sampled_texture_array_count(
    arena: &IrArena,
    env: &mut dyn Environment,
    to_replace: &[TextureInst],
    handle_program_types: &HashMap<u32, TextureType>,
) -> u32 {
    // Arrays, not instructions: every instruction reading an array shares its descriptor. Arrays
    // differ where their descriptors do (Descriptors::add) except for the count, which the cap
    // sets: two arrays differing only in count share a descriptor once both reach it.
    let mut arrays: Vec<(u32, u32, u32, bool, u32, u32, u32, u32, u32, u32, bool)> =
        Vec::with_capacity(8);
    for inst in to_replace {
        let cbuf = &inst.cbuf;
        let ir_inst = arena.inst(inst.inst);
        let opcode = indexed_instruction(ir_inst);
        if cbuf.count <= 1 || is_storage_image_opcode(opcode) {
            continue;
        }
        // The type the replace loop gives the instruction: a size query carries none until then.
        let mut flags = ir_inst.texture_inst_info();
        flags.set_ty(resolved_texture_type(arena, env, inst, opcode, handle_program_types));
        if flags.ty() != TextureType::Buffer {
            let array = (
                cbuf.index,
                cbuf.offset,
                cbuf.shift_left,
                cbuf.has_secondary,
                cbuf.secondary_index,
                cbuf.secondary_offset,
                cbuf.secondary_shift_left,
                descriptor_size_shift(cbuf),
                cbuf.handle_program,
                flags.ty() as u32,
                flags.is_depth(),
            );
            if !arrays.contains(&array) {
                arrays.push(array);
            }
        }
    }
    arrays.len() as u32
}

fn is_bindless(inst: &Inst) -> bool {
    match inst.opcode() {
        Opcode::BindlessImageSampleImplicitLod
        | Opcode::BindlessImageSampleExplicitLod
        | Opcode::BindlessImageSampleDrefImplicitLod
        | Opcode::BindlessImageSampleDrefExplicitLod
        | Opcode::BindlessImageGather
        | Opcode::BindlessImageGatherDref
        | Opcode::BindlessImageFetch
        | Opcode::BindlessImageQueryDimensions
        | Opcode::BindlessImageQueryLod
        | Opcode::BindlessImageGradient
        | Opcode::BindlessImageRead
        | Opcode::BindlessImageWrite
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
        | Opcode::BindlessImageAtomicExchange32 => true,
        Opcode::BoundImageSampleImplicitLod
        | Opcode::BoundImageSampleExplicitLod
        | Opcode::BoundImageSampleDrefImplicitLod
        | Opcode::BoundImageSampleDrefExplicitLod
        | Opcode::BoundImageGather
        | Opcode::BoundImageGatherDref
        | Opcode::BoundImageFetch
        | Opcode::BoundImageQueryDimensions
        | Opcode::BoundImageQueryLod
        | Opcode::BoundImageGradient
        | Opcode::BoundImageRead
        | Opcode::BoundImageWrite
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
        | Opcode::BoundImageAtomicExchange32 => false,
        other => throw_invalid_argument(format!("Invalid opcode {other}")),
    }
}

const fn is_texture_instruction(inst: &Inst) -> bool {
    !matches!(indexed_instruction(inst), Opcode::Void)
}

// Per-pass caches

fn read_cbuf_cached(env: &mut dyn Environment, index: u32, offset: u32) -> u32 {
    let key = CbufWordKey { index, offset };
    if let Some(&v) = env.caches_mut().cbuf_word_cache.get(&key) {
        return v;
    }
    let v = env.read_cbuf_value(index, offset);
    env.caches_mut().cbuf_word_cache.insert(key, v);
    v
}

fn get_texture_handle_cached(env: &mut dyn Environment, cbuf: &ConstBufferAddr) -> u32 {
    let key = HandleKey {
        index: cbuf.index,
        offset: cbuf.offset,
        shift_left: cbuf.shift_left,
        sec_index: cbuf.secondary_index,
        sec_offset: cbuf.secondary_offset,
        sec_shift_left: cbuf.secondary_shift_left,
        count: cbuf.count,
        has_secondary: cbuf.has_secondary,
    };
    if let Some(&h) = env.caches_mut().handle_cache.get(&key) {
        return h;
    }
    let sec_idx = if cbuf.has_secondary { cbuf.secondary_index } else { cbuf.index };
    let sec_off = if cbuf.has_secondary { cbuf.secondary_offset } else { cbuf.offset };
    let lhs = read_cbuf_cached(env, cbuf.index, cbuf.offset).wrapping_shl(cbuf.shift_left);
    let rhs = read_cbuf_cached(env, sec_idx, sec_off).wrapping_shl(cbuf.secondary_shift_left);
    let handle = lhs | rhs;
    env.caches_mut().handle_cache.insert(key, handle);
    handle
}

// A handle computed per draw has no descriptor to read at translation time: assume an ordinary
// floating-point 2D texture, the instruction's own type deciding the rest (see the texture_pass
// ImageQueryDimensions case, which has none).
fn read_texture_type_cached(env: &mut dyn Environment, cbuf: &ConstBufferAddr) -> TextureType {
    if cbuf.handle_program != u32::MAX {
        return TextureType::Color2D;
    }
    let handle = get_texture_handle_cached(env, cbuf);
    env.read_texture_type(handle)
}

fn read_texture_pixel_format_cached(
    env: &mut dyn Environment,
    cbuf: &ConstBufferAddr,
) -> TexturePixelFormat {
    if cbuf.handle_program != u32::MAX {
        return TexturePixelFormat::A8B8G8R8_UNORM;
    }
    let handle = get_texture_handle_cached(env, cbuf);
    env.read_texture_pixel_format(handle)
}

fn is_texture_pixel_format_integer_cached(
    env: &mut dyn Environment,
    cbuf: &ConstBufferAddr,
) -> bool {
    if cbuf.handle_program != u32::MAX {
        return false;
    }
    let handle = get_texture_handle_cached(env, cbuf);
    env.is_texture_pixel_format_integer(handle)
}

// One search for a handle: from an outermost track_cached call, through the track_cached calls
// the BitwiseOr32, shift-by-immediate, and BitwiseAnd32 cases make for their operands.
struct TrackSearch {
    /// The keys being tracked, outermost first.
    resolving: Vec<InstRef>,
    /// The keys this search added to the cache.
    cached: Vec<InstRef>,
    /// Set when the search came back to a key it was resolving.
    cut: bool,
}

fn track_cached(
    arena: &IrArena,
    v: Value,
    env: &mut dyn Environment,
    host_info: &HostTranslateInfo,
    block: BlockRef,
    search: Option<&mut TrackSearch>,
) -> Option<ConstBufferAddr> {
    let Some(key) = v.try_inst_recursive(arena) else {
        return track(arena, v, env, host_info, block, search);
    };
    if let Some(&cached) = env.caches_mut().track_cache.get(&key) {
        return Some(cached);
    }
    // A value carried around a loop through one of those operations (shifted or masked each time
    // round) brings the search back to a key it is still resolving. A result is cached only once
    // found, so the search would recurse until the stack ran out; answering the re-entry with
    // nothing would leave a guess (the loop's entry word with one application of the operation).
    // A re-entry cuts the whole search instead: nothing more is tracked, nothing it found is kept,
    // and the outermost call answers that it cannot track, as for any other value computed in a
    // way it cannot follow. A search that never comes back to a key is not changed.
    if let Some(search) = search {
        if search.cut || search.resolving.contains(&key) {
            search.cut = true;
            return None;
        }
        search.resolving.push(key);
        let found = track(arena, v, env, host_info, block, Some(&mut *search));
        search.resolving.pop();
        if search.cut {
            return None;
        }
        if let Some(addr) = found {
            env.caches_mut().track_cache.insert(key, addr);
            search.cached.push(key);
        }
        return found;
    }
    let mut local_search = TrackSearch { resolving: vec![key], cached: Vec::new(), cut: false };
    let found = track(arena, v, env, host_info, block, Some(&mut local_search));
    if local_search.cut {
        let cache = &mut env.caches_mut().track_cache;
        for inner in local_search.cached {
            cache.remove(&inner);
        }
        return None;
    }
    if let Some(addr) = found {
        env.caches_mut().track_cache.insert(key, addr);
    }
    found
}

const fn is_memory_load(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::LoadGlobalU8
            | Opcode::LoadGlobalS8
            | Opcode::LoadGlobalU16
            | Opcode::LoadGlobalS16
            | Opcode::LoadGlobal32
            | Opcode::LoadGlobal64
            | Opcode::LoadGlobal128
            | Opcode::LoadStorageU8
            | Opcode::LoadStorageS8
            | Opcode::LoadStorageU16
            | Opcode::LoadStorageS16
            | Opcode::LoadStorage32
            | Opcode::LoadStorage64
            | Opcode::LoadStorage128
            | Opcode::LoadLocal
            | Opcode::LoadSharedU8
            | Opcode::LoadSharedS8
            | Opcode::LoadSharedU16
            | Opcode::LoadSharedS16
            | Opcode::LoadSharedU32
            | Opcode::LoadSharedU64
            | Opcode::LoadSharedU128
    )
}

const fn is_cbuf_load(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::GetCbufU8
            | Opcode::GetCbufS8
            | Opcode::GetCbufU16
            | Opcode::GetCbufS16
            | Opcode::GetCbufU32
            | Opcode::GetCbufU32x2
    )
}

const fn is_float_value(inst: &Inst) -> bool {
    const FLOATS: Type = Type(
        Type::F16.0
            | Type::F32.0
            | Type::F64.0
            | Type::F16X2.0
            | Type::F16X3.0
            | Type::F16X4.0
            | Type::F32X2.0
            | Type::F32X3.0
            | Type::F32X4.0
            | Type::F64X2.0
            | Type::F64X3.0
            | Type::F64X4.0,
    );
    inst.ty().intersects(FLOATS)
}

// Whether target is reachable from value without passing through a memory load. A word reached
// only through loads is part of an address the program dereferences, never the handle itself.
fn reaches_outside_loads(
    arena: &IrArena,
    value: Value,
    target: Option<InstRef>,
    block: BlockRef,
) -> bool {
    let start = resolve_conditional_phi(arena, value, block);
    let Some(target) = target else {
        return true;
    };
    if start.is_immediate(arena) {
        return true;
    }
    let start_inst = start.inst_recursive(arena);
    let mut visited = HashSet::new();
    visited.insert(start_inst);
    let mut queue = VecDeque::new();
    queue.push_back(start_inst);
    while let Some(inst_ref) = queue.pop_front() {
        if inst_ref == target {
            return true;
        }
        let inst = arena.inst(inst_ref);
        let op = inst.opcode();
        if is_memory_load(op) || is_cbuf_load(op) {
            continue;
        }
        for arg in (0..inst.num_args()).rev() {
            let arg_value = resolve_conditional_phi(arena, inst.arg(arg), block);
            if arg_value.is_immediate(arena) {
                continue;
            }
            let arg_inst = arg_value.inst_recursive(arena);
            if visited.insert(arg_inst) {
                queue.push_back(arg_inst);
            }
        }
    }
    false
}

fn reads_cbuf_at_dynamic_offset(arena: &IrArena, value: Value) -> bool {
    let resolved = value.resolve(arena);
    if resolved.is_immediate(arena) {
        return false;
    }
    let inst = arena.inst(resolved.inst_recursive(arena));
    inst.opcode() == Opcode::GetCbufU32 && !inst.arg(1).resolve(arena).is_immediate(arena)
}

fn track(
    arena: &IrArena,
    value: Value,
    env: &mut dyn Environment,
    host_info: &HostTranslateInfo,
    block: BlockRef,
    mut search: Option<&mut TrackSearch>,
) -> Option<ConstBufferAddr> {
    TRACK_CALLS.with(|c| c.set(c.get() + 1));
    // A value loaded from memory is not a constant buffer word, whatever its address is built
    // from: the search does not look into a load's operands (a handle read from a storage
    // buffer would otherwise be taken from the buffer's address in the constant buffer).
    let start = resolve_conditional_phi(arena, value, block);
    if start.is_immediate(arena) {
        return None;
    }
    let start_inst = start.inst_recursive(arena);
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    queue.push_back(start_inst);
    visited.insert(start_inst);
    while let Some(inst_ref) = queue.pop_front() {
        // A cut search's answer is discarded (track_cached): do not walk on for it.
        if let Some(s) = search.as_deref()
            && s.cut
        {
            return None;
        }
        if let Some(result) =
            try_get_const_buffer(arena, inst_ref, env, host_info, block, search.as_deref_mut())
        {
            return Some(result);
        }
        let inst = arena.inst(inst_ref);
        let op = inst.opcode();
        // table[dynamic] | word: the word alone is not the handle.
        if op == Opcode::BitwiseOr32
            && (reads_cbuf_at_dynamic_offset(arena, inst.arg(0))
                || reads_cbuf_at_dynamic_offset(arena, inst.arg(1)))
        {
            return None;
        }
        if is_memory_load(op) || is_cbuf_load(op) {
            continue;
        }
        // Nor into a texture instruction or floating-point math: no handle is made from them,
        // while a register the program reuses for the handle and for a sample result (a Phi of
        // both) would lead the search through the sample's coordinates to an unrelated word.
        if is_texture_instruction(inst) || is_float_value(inst) {
            continue;
        }
        for arg in (0..inst.num_args()).rev() {
            let arg_value = resolve_conditional_phi(arena, inst.arg(arg), block);
            if arg_value.is_immediate(arena) {
                continue;
            }
            let arg_inst = arg_value.inst_recursive(arena);
            if visited.insert(arg_inst) {
                queue.push_back(arg_inst);
            }
        }
    }
    None
}

const fn is_undefined(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::UndefU1 | Opcode::UndefU8 | Opcode::UndefU16 | Opcode::UndefU32 | Opcode::UndefU64
    )
}

/// Mutable state for building a handle stack-machine program for one bindless instruction.
struct HandleBuildState {
    /// The first operation not supported.
    failure: Opcode,
    /// Values already emitted by the program being built, by the slot that keeps them.
    slots: HashMap<InstRef, u32>,
    /// Number of Tee/Load slots currently allocated.
    slot_count: u32,
    /// Current nesting depth of `build_handle_program`.
    depth: i32,
    /// Set when the build went past `MAX_HANDLE_DEPTH`.
    too_deep: bool,
    /// Whether a per-invocation index word scaled into a table offset may become `HandleOp::Index`.
    index_allowed: bool,
    /// Captured per-invocation index word for the descriptor array.
    index: Value,
    /// Number of surrounding memory/cbuf loads whose address is currently being built.
    load_depth: i32,
    /// Number of enclosing constant-scale operations (shift/mul) around the current operand.
    scaled: i32,
}

impl Default for HandleBuildState {
    fn default() -> Self {
        Self {
            failure: Opcode::Void,
            slots: HashMap::new(),
            slot_count: 0,
            depth: 0,
            too_deep: false,
            index_allowed: false,
            index: Value::Void,
            load_depth: 0,
            scaled: 0,
        }
    }
}

fn build_handle_program(
    arena: &IrArena,
    post_order_blocks: &[BlockRef],
    dominance: &mut Option<Dominance>,
    state: &mut HandleBuildState,
    value: Value,
    code: &mut Vec<u32>,
    budget: &mut i32,
    block: BlockRef,
) -> bool {
    if value.is_immediate(arena) {
        return build_handle_node(
            arena,
            post_order_blocks,
            dominance,
            state,
            value,
            code,
            budget,
            block,
        );
    }
    if state.depth >= MAX_HANDLE_DEPTH {
        state.failure = arena.inst(value.inst_recursive(arena)).opcode();
        state.too_deep = true;
        *budget = -1;
        return false;
    }
    let outermost = state.depth == 0;
    state.depth += 1;
    if outermost {
        state.slots.clear();
        state.slot_count = 0;
    }
    let inst_ref = value.inst_recursive(arena);
    let result = if let Some(&slot) = state.slots.get(&inst_ref) {
        if slot == u32::MAX {
            // Reached again while building it: a loop carries the value, which no single
            // evaluation can give.
            state.failure = Opcode::Phi;
            false
        } else {
            code.push(HandleOp::Load as u32);
            code.push(slot);
            true
        }
    } else {
        state.slots.insert(inst_ref, u32::MAX);
        let start = code.len();
        let first_slot = state.slot_count;
        let index_before = state.index;
        let built = build_handle_node(
            arena,
            post_order_blocks,
            dominance,
            state,
            value,
            code,
            budget,
            block,
        );
        state.slots.remove(&inst_ref);
        if !built {
            // The Tee of every value the dropped code kept goes with it: a later use of one of
            // them (another Phi input) must build it again, not load a slot nothing wrote. So
            // does an index word the dropped code took.
            state.index = index_before;
            code.truncate(start);
            state.slots.retain(|_, &mut s| s == u32::MAX || s < first_slot);
            state.slot_count = first_slot;
        }
        if built && arena.inst(inst_ref).use_count() > 1 && state.slots.len() < 256 {
            let slot = state.slot_count;
            state.slot_count += 1;
            state.slots.insert(inst_ref, slot);
            code.push(HandleOp::Tee as u32);
            code.push(slot);
        }
        built
    };
    state.depth -= 1;
    if outermost {
        state.slots.clear();
        state.slot_count = 0;
    }
    result
}

fn capture_handle_index(
    arena: &IrArena,
    state: &mut HandleBuildState,
    code: &mut Vec<u32>,
    candidate: Value,
) -> bool {
    if !state.index_allowed
        || state.load_depth == 0
        || state.scaled == 0
        || candidate.is_immediate(arena)
        || candidate.ty(arena) != Type::U32
    {
        return false;
    }
    let candidate_inst = candidate.inst_recursive(arena);
    if !state.index.is_empty() && state.index.inst_recursive(arena) != candidate_inst {
        return false;
    }
    state.index = Value::Inst(candidate_inst);
    code.push(HandleOp::Index as u32);
    true
}

fn build_scaled_operand(
    arena: &IrArena,
    post_order_blocks: &[BlockRef],
    dominance: &mut Option<Dominance>,
    state: &mut HandleBuildState,
    operand: Value,
    code: &mut Vec<u32>,
    budget: &mut i32,
    block: BlockRef,
) -> bool {
    if !state.index.is_empty()
        && !operand.is_immediate(arena)
        && state.index.inst_recursive(arena) == operand.inst_recursive(arena)
    {
        code.push(HandleOp::Index as u32);
        return true;
    }
    build_handle_program(arena, post_order_blocks, dominance, state, operand, code, budget, block)
        || capture_handle_index(arena, state, code, operand)
}

fn build_handle_load_word(
    arena: &IrArena,
    post_order_blocks: &[BlockRef],
    dominance: &mut Option<Dominance>,
    state: &mut HandleBuildState,
    outer_value: Value,
    source_ref: InstRef,
    extra: u32,
    code: &mut Vec<u32>,
    budget: &mut i32,
    block: BlockRef,
) -> bool {
    let source = arena.inst(source_ref);
    let build_address = |state: &mut HandleBuildState,
                         dominance: &mut Option<Dominance>,
                         code: &mut Vec<u32>,
                         budget: &mut i32,
                         offset: Value|
     -> bool {
        // The read's address. One for a word that gives another read's address must be
        // computable on its own: the word is the index word otherwise.
        let allowed = state.index_allowed;
        let scaled = state.scaled;
        state.index_allowed = allowed && state.load_depth == 0;
        state.scaled = 0;
        state.load_depth += 1;
        let built = build_handle_program(
            arena,
            post_order_blocks,
            dominance,
            state,
            offset,
            code,
            budget,
            block,
        );
        state.load_depth -= 1;
        state.scaled = scaled;
        state.index_allowed = allowed;
        built
    };
    let add_extra = |code: &mut Vec<u32>| {
        if extra != 0 {
            code.push(HandleOp::Immediate as u32);
            code.push(extra);
            code.push(HandleOp::Add as u32);
        }
    };
    match source.opcode() {
        Opcode::GetCbufU32 | Opcode::GetCbufU32x2 => {
            let index = source.arg(0);
            let offset = source.arg(1);
            if !index.is_immediate(arena) {
                return false;
            }
            if offset.is_immediate(arena) {
                code.push(HandleOp::Cbuf as u32);
                code.push(index.u32(arena));
                code.push(offset.u32(arena).wrapping_add(extra));
                return true;
            }
            if !build_address(state, dominance, code, budget, offset) {
                return capture_handle_index(arena, state, code, outer_value);
            }
            add_extra(code);
            code.push(HandleOp::CbufDynamic as u32);
            code.push(index.u32(arena));
            true
        }
        Opcode::LoadStorage32 | Opcode::LoadStorage64 | Opcode::LoadStorage128 => {
            let binding = source.arg(0);
            if !binding.is_immediate(arena) {
                return false;
            }
            if !build_address(state, dominance, code, budget, source.arg(1)) {
                return capture_handle_index(arena, state, code, outer_value);
            }
            add_extra(code);
            code.push(HandleOp::Storage as u32);
            code.push(binding.u32(arena));
            true
        }
        _ => false,
    }
}

fn build_handle_node(
    arena: &IrArena,
    post_order_blocks: &[BlockRef],
    dominance: &mut Option<Dominance>,
    state: &mut HandleBuildState,
    value: Value,
    code: &mut Vec<u32>,
    budget: &mut i32,
    block: BlockRef,
) -> bool {
    *budget -= 1;
    if *budget < 0 {
        return false;
    }
    if value.is_immediate(arena) {
        code.push(HandleOp::Immediate as u32);
        let imm =
            if value.ty(arena) == Type::U1 { u32::from(value.u1(arena)) } else { value.u32(arena) };
        code.push(imm);
        return true;
    }
    let inst_ref = value.inst_recursive(arena);
    let inst = arena.inst(inst_ref);
    let op = inst.opcode();

    macro_rules! build_arg {
        ($idx:expr) => {
            build_handle_program(
                arena,
                post_order_blocks,
                dominance,
                state,
                inst.arg($idx),
                code,
                budget,
                block,
            )
        };
    }
    macro_rules! binary {
        ($hop:expr) => {{
            if !build_arg!(0) || !build_arg!(1) {
                return false;
            }
            code.push($hop as u32);
            true
        }};
    }
    macro_rules! unary {
        ($hop:expr) => {{
            if !build_arg!(0) {
                return false;
            }
            code.push($hop as u32);
            true
        }};
    }

    match op {
        Opcode::Identity
        | Opcode::ConditionRef
        | Opcode::ShuffleIndex // a value made uniform (R2UR): the same in every lane
        | Opcode::VoteAny      // of a condition on per-draw words only, the same in every lane
        | Opcode::VoteAll => build_arg!(0),
        Opcode::GetCbufU32 | Opcode::LoadStorage32 => build_handle_load_word(
            arena,
            post_order_blocks,
            dominance,
            state,
            value,
            inst_ref,
            0,
            code,
            budget,
            block,
        ),
        Opcode::CompositeExtractU32x2
        | Opcode::CompositeExtractU32x3
        | Opcode::CompositeExtractU32x4 => {
            // A word of a wider load (a handle in a table entry read 16 bytes at a time).
            let element = inst.arg(1);
            if !element.is_immediate(arena) || inst.arg(0).is_immediate(arena) {
                state.failure = op;
                return false;
            }
            build_handle_load_word(
                arena,
                post_order_blocks,
                dominance,
                state,
                value,
                inst.arg(0).inst_recursive(arena),
                element.u32(arena).wrapping_mul(4),
                code,
                budget,
                block,
            )
        }
        Opcode::Phi => {
            // Keep the incoming value that is defined; of two, the one made uniform (the
            // register-to-uniform move a conditional block makes for the handle).
            let resolved = resolve_conditional_phi(arena, value, block);
            if resolved.is_immediate(arena) || resolved.inst_recursive(arena) != inst_ref {
                return build_handle_program(
                    arena,
                    post_order_blocks,
                    dominance,
                    state,
                    resolved,
                    code,
                    budget,
                    block,
                );
            }
            let num_args = inst.num_args();
            let mut chosen: Option<usize> = None;
            for arg in 0..num_args {
                let incoming = inst.arg(arg);
                if !incoming.is_immediate(arena)
                    && is_undefined(arena.inst(incoming.inst_recursive(arena)).opcode())
                {
                    continue;
                }
                let mut probe = incoming;
                let mut shuffled = false;
                for _ in 0..8 {
                    if probe.is_immediate(arena) {
                        break;
                    }
                    let probe_inst = arena.inst(probe.inst_recursive(arena));
                    if probe_inst.opcode() == Opcode::ShuffleIndex {
                        shuffled = true;
                        break;
                    }
                    if probe_inst.opcode() != Opcode::Identity {
                        break;
                    }
                    probe = probe_inst.arg(0);
                }
                if chosen.is_none() || shuffled {
                    chosen = Some(arg);
                }
            }
            if let Some(c) = chosen
                && build_arg!(c)
            {
                return true;
            }
            for arg in 0..num_args {
                let incoming = inst.arg(arg);
                if Some(arg) == chosen
                    || (!incoming.is_immediate(arena)
                        && is_undefined(arena.inst(incoming.inst_recursive(arena)).opcode()))
                {
                    continue;
                }
                if build_arg!(arg) {
                    return true;
                }
            }
            false
        }
        Opcode::IAdd32 => binary!(HandleOp::Add),
        Opcode::ISub32 => binary!(HandleOp::Sub),
        Opcode::IMul32 | Opcode::ShiftLeftLogical32 => {
            // By a constant: an index scaled to a byte offset (see capture_handle_index).
            let is_shift = op == Opcode::ShiftLeftLogical32;
            let scaled =
                inst.arg(1).is_immediate(arena) || (!is_shift && inst.arg(0).is_immediate(arena));
            if scaled {
                state.scaled += 1;
            }
            let built = if scaled {
                build_scaled_operand(
                    arena,
                    post_order_blocks,
                    dominance,
                    state,
                    inst.arg(0),
                    code,
                    budget,
                    block,
                ) && build_scaled_operand(
                    arena,
                    post_order_blocks,
                    dominance,
                    state,
                    inst.arg(1),
                    code,
                    budget,
                    block,
                )
            } else {
                build_arg!(0) && build_arg!(1)
            };
            if scaled {
                state.scaled -= 1;
            }
            if !built {
                return false;
            }
            code.push(if is_shift {
                HandleOp::Shl as u32
            } else {
                HandleOp::Mul as u32
            });
            true
        }
        Opcode::BitwiseAnd32 => binary!(HandleOp::And),
        Opcode::BitwiseOr32 => binary!(HandleOp::Or),
        Opcode::BitwiseXor32 => binary!(HandleOp::Xor),
        Opcode::ShiftRightLogical32 => binary!(HandleOp::Shr),
        Opcode::ShiftRightArithmetic32 => binary!(HandleOp::Sar),
        Opcode::INeg32 => unary!(HandleOp::Neg),
        Opcode::BitwiseNot32 => unary!(HandleOp::Not),
        Opcode::UMin32 => binary!(HandleOp::UMin),
        Opcode::UMax32 => binary!(HandleOp::UMax),
        Opcode::SMin32 => binary!(HandleOp::SMin),
        Opcode::SMax32 => binary!(HandleOp::SMax),
        Opcode::SLessThan => binary!(HandleOp::SLt),
        Opcode::SLessThanEqual => binary!(HandleOp::SLe),
        Opcode::SGreaterThan => binary!(HandleOp::SGt),
        Opcode::SGreaterThanEqual => binary!(HandleOp::SGe),
        Opcode::ULessThan => binary!(HandleOp::ULt),
        Opcode::ULessThanEqual => binary!(HandleOp::ULe),
        Opcode::UGreaterThan => binary!(HandleOp::UGt),
        Opcode::UGreaterThanEqual => binary!(HandleOp::UGe),
        Opcode::IEqual => binary!(HandleOp::Eq),
        Opcode::INotEqual => binary!(HandleOp::Ne),
        Opcode::LogicalAnd => binary!(HandleOp::LAnd),
        Opcode::LogicalOr => binary!(HandleOp::LOr),
        Opcode::LogicalXor => binary!(HandleOp::LXor),
        Opcode::LogicalNot => unary!(HandleOp::LNot),
        Opcode::GetZeroFromOp => {
            // The flag a producing operation sets on its result.
            if !build_arg!(0) {
                return false;
            }
            code.push(HandleOp::Immediate as u32);
            code.push(0);
            code.push(HandleOp::Eq as u32);
            true
        }
        Opcode::GetSignFromOp => {
            if !build_arg!(0) {
                return false;
            }
            code.push(HandleOp::Immediate as u32);
            code.push(0);
            code.push(HandleOp::SLt as u32);
            true
        }
        Opcode::GetCarryFromOp => {
            // The carry of a 32-bit addition: the sum below an operand.
            let op_val = inst.arg(0);
            if op_val.is_immediate(arena)
                || arena.inst(op_val.inst_recursive(arena)).opcode() != Opcode::IAdd32
            {
                state.failure = op;
                return false;
            }
            let add_arg0 = arena.inst(op_val.inst_recursive(arena)).arg(0);
            if !build_handle_program(
                arena,
                post_order_blocks,
                dominance,
                state,
                op_val,
                code,
                budget,
                block,
            ) || !build_handle_program(
                arena,
                post_order_blocks,
                dominance,
                state,
                add_arg0,
                code,
                budget,
                block,
            ) {
                return false;
            }
            code.push(HandleOp::ULt as u32);
            true
        }
        Opcode::BitCastU32F32 | Opcode::BitCastF32U32 => build_arg!(0),
        Opcode::UndefU1 | Opcode::UndefU32 => {
            // Read before any write on some path: no value to compute, take zero.
            code.push(HandleOp::Immediate as u32);
            code.push(0);
            true
        }
        Opcode::BitFieldUExtract => {
            // (base >> offset) & ((1 << count) - 1), the shift by 32 giving the all-ones mask.
            // A 32-bit multiply by a stride may be split into low/high 16-bit extracts of the
            // same per-invocation index.
            let built_base = if inst.arg(1).is_immediate(arena) && inst.arg(2).is_immediate(arena) {
                build_scaled_operand(
                    arena,
                    post_order_blocks,
                    dominance,
                    state,
                    inst.arg(0),
                    code,
                    budget,
                    block,
                )
            } else {
                build_arg!(0)
            };
            if !built_base || !build_arg!(1) {
                return false;
            }
            code.push(HandleOp::Shr as u32);
            code.push(HandleOp::Immediate as u32);
            code.push(1);
            if !build_arg!(2) {
                return false;
            }
            code.push(HandleOp::Shl as u32);
            code.push(HandleOp::Immediate as u32);
            code.push(1);
            code.push(HandleOp::Sub as u32);
            code.push(HandleOp::And as u32);
            true
        }
        Opcode::BitFieldSExtract => {
            // (base << (32 - offset - count)) >> (32 - count), arithmetic.
            if !build_arg!(0) {
                return false;
            }
            code.push(HandleOp::Immediate as u32);
            code.push(32);
            if !build_arg!(1) {
                return false;
            }
            code.push(HandleOp::Sub as u32);
            if !build_arg!(2) {
                return false;
            }
            code.push(HandleOp::Sub as u32);
            code.push(HandleOp::Shl as u32);
            code.push(HandleOp::Immediate as u32);
            code.push(32);
            if !build_arg!(2) {
                return false;
            }
            code.push(HandleOp::Sub as u32);
            code.push(HandleOp::Sar as u32);
            true
        }
        Opcode::BitFieldInsert => {
            // (base & ~mask) | ((insert << offset) & mask), mask = ((1 << count) - 1) << offset.
            let emit_mask = |state: &mut HandleBuildState,
                             dominance: &mut Option<Dominance>,
                             code: &mut Vec<u32>,
                             budget: &mut i32|
             -> bool {
                code.push(HandleOp::Immediate as u32);
                code.push(1);
                if !build_handle_program(
                    arena,
                    post_order_blocks,
                    dominance,
                    state,
                    inst.arg(3),
                    code,
                    budget,
                    block,
                ) {
                    return false;
                }
                code.push(HandleOp::Shl as u32);
                code.push(HandleOp::Immediate as u32);
                code.push(1);
                code.push(HandleOp::Sub as u32);
                if !build_handle_program(
                    arena,
                    post_order_blocks,
                    dominance,
                    state,
                    inst.arg(2),
                    code,
                    budget,
                    block,
                ) {
                    return false;
                }
                code.push(HandleOp::Shl as u32);
                true
            };
            if !build_arg!(0) || !emit_mask(state, dominance, code, budget) {
                return false;
            }
            code.push(HandleOp::Not as u32);
            code.push(HandleOp::And as u32);
            if !build_arg!(1) || !build_arg!(2) {
                return false;
            }
            code.push(HandleOp::Shl as u32);
            if !emit_mask(state, dominance, code, budget) {
                return false;
            }
            code.push(HandleOp::And as u32);
            code.push(HandleOp::Or as u32);
            true
        }
        Opcode::UClamp32 | Opcode::SClamp32 => {
            let is_signed = op == Opcode::SClamp32;
            if !build_arg!(0) || !build_arg!(1) {
                return false;
            }
            code.push(if is_signed {
                HandleOp::SMax as u32
            } else {
                HandleOp::UMax as u32
            });
            if !build_arg!(2) {
                return false;
            }
            code.push(if is_signed {
                HandleOp::SMin as u32
            } else {
                HandleOp::UMin as u32
            });
            true
        }
        Opcode::SelectU1 | Opcode::SelectU32 => {
            if !build_arg!(0) || !build_arg!(1) || !build_arg!(2) {
                return false;
            }
            code.push(HandleOp::Select as u32);
            true
        }
        Opcode::LoadSharedU32 => {
            if state.load_depth > 0
                && let Some(word) = spilled_word(arena, post_order_blocks, dominance, inst_ref)
            {
                return build_handle_program(
                    arena,
                    post_order_blocks,
                    dominance,
                    state,
                    word,
                    code,
                    budget,
                    block,
                );
            }
            state.failure = op;
            false
        }
        _ => {
            state.failure = op;
            false
        }
    }
}

// The operands following op in a handle program.
const fn handle_operands(op: HandleOp) -> usize {
    match op {
        HandleOp::Cbuf => 2,
        HandleOp::Immediate
        | HandleOp::CbufDynamic
        | HandleOp::Storage
        | HandleOp::Tee
        | HandleOp::Load => 1,
        _ => 0,
    }
}

// Drops the Tee operations ending a program (they keep the result for nothing), so that two
// instructions reading the same handle share the program and the descriptor.
fn trim_trailing_tees(code: &mut Vec<u32>) {
    let mut end = 0usize;
    let mut pc = 0usize;
    while pc < code.len() {
        let Some(op) = HandleOp::from_u32(code[pc]) else {
            break;
        };
        pc += 1;
        pc += handle_operands(op);
        if op != HandleOp::Tee {
            end = pc.min(code.len());
        }
    }
    code.truncate(end);
}

// The block of each instruction and the immediate dominator of each block of the program,
// built when a handle program first needs them (Cooper, Harvey and Kennedy, over post-order
// numbers).
struct Dominance {
    numbers: HashMap<BlockRef, usize>,
    blocks: HashMap<InstRef, BlockRef>,
    idom: Vec<usize>,
}

impl Dominance {
    const NONE: usize = usize::MAX;

    fn new(arena: &IrArena, post_order_blocks: &[BlockRef]) -> Self {
        let mut numbers = HashMap::with_capacity(post_order_blocks.len());
        let mut blocks = HashMap::new();
        for (number, &block) in post_order_blocks.iter().enumerate() {
            numbers.insert(block, number);
            for inst_ref in arena.block_iter(block) {
                blocks.insert(inst_ref, block);
            }
        }
        let mut idom = vec![Self::NONE; post_order_blocks.len()];
        if post_order_blocks.is_empty() {
            return Self { numbers, blocks, idom };
        }
        let entry = post_order_blocks.len() - 1;
        idom[entry] = entry;
        let intersect = |idom: &[usize], mut lhs: usize, mut rhs: usize| -> usize {
            while lhs != rhs {
                while lhs < rhs {
                    lhs = idom[lhs];
                }
                while rhs < lhs {
                    rhs = idom[rhs];
                }
            }
            lhs
        };
        let mut changed = true;
        while changed {
            changed = false;
            for number in (0..entry).rev() {
                let mut dominator = Self::NONE;
                for &predecessor in arena.block(post_order_blocks[number]).imm_predecessors() {
                    let Some(&pred_num) = numbers.get(&predecessor) else {
                        continue;
                    };
                    if idom[pred_num] == Self::NONE {
                        continue;
                    }
                    dominator = if dominator == Self::NONE {
                        pred_num
                    } else {
                        intersect(&idom, pred_num, dominator)
                    };
                }
                if dominator != idom[number] {
                    idom[number] = dominator;
                    changed = true;
                }
            }
        }
        Self { numbers, blocks, idom }
    }

    /// Whether `def` runs before `use_inst` on every path to `use_inst`.
    fn dominates(&self, arena: &IrArena, def: InstRef, use_inst: InstRef) -> bool {
        let Some(&def_block) = self.blocks.get(&def) else {
            return false;
        };
        let Some(&use_block) = self.blocks.get(&use_inst) else {
            return false;
        };
        if def_block == use_block {
            for inst_ref in arena.block_iter(def_block) {
                if inst_ref == def {
                    return true;
                }
                if inst_ref == use_inst {
                    return false;
                }
            }
            return false;
        }
        let target = self.numbers[&def_block];
        let mut number = self.numbers[&use_block];
        while self.idom[number] != Self::NONE {
            if self.idom[number] == number {
                return false; // the entry
            }
            number = self.idom[number];
            if number == target {
                return true;
            }
        }
        false
    }
}

// The one value a web of Phis carries (a stack pointer through loops), else the value itself.
fn through_phis(arena: &IrArena, value: Value) -> Value {
    let start = value.resolve(arena);
    let mut leaf: Option<Value> = None;
    let mut visited: HashSet<InstRef> = HashSet::new();
    let mut pending: Vec<Value> = vec![start];
    while let Some(raw) = pending.pop() {
        let current = raw.resolve(arena);
        if !current.is_immediate(arena) {
            let inst_ref = current.inst_recursive(arena);
            let inst = arena.inst(inst_ref);
            if inst.opcode() == Opcode::Phi {
                if visited.insert(inst_ref) {
                    for arg in 0..inst.num_args() {
                        pending.push(inst.arg(arg));
                    }
                }
                continue;
            }
        }
        if let Some(prev) = leaf
            && prev != current
        {
            return start;
        }
        leaf = Some(current);
    }
    leaf.unwrap_or(start)
}

fn shared_address(arena: &IrArena, address: Value) -> (Option<InstRef>, u32) {
    let value = through_phis(arena, address);
    if value.is_immediate(arena) {
        return (None, value.u32(arena));
    }
    let inst_ref = value.inst_recursive(arena);
    let inst = arena.inst(inst_ref);
    if inst.opcode() == Opcode::IAdd32 {
        let lhs = through_phis(arena, inst.arg(0));
        let rhs = through_phis(arena, inst.arg(1));
        if rhs.is_immediate(arena) && !lhs.is_immediate(arena) {
            return (Some(lhs.inst_recursive(arena)), rhs.u32(arena));
        }
        if lhs.is_immediate(arena) && !rhs.is_immediate(arena) {
            return (Some(rhs.inst_recursive(arena)), lhs.u32(arena));
        }
    }
    (Some(inst_ref), 0)
}

// The value of the only store a shared memory load can read: one 32-bit store to its address
// that runs before it, with every other shared memory write provably elsewhere.
fn spilled_word(
    arena: &IrArena,
    post_order_blocks: &[BlockRef],
    dominance: &mut Option<Dominance>,
    load_ref: InstRef,
) -> Option<Value> {
    let (base, offset) = shared_address(arena, arena.inst(load_ref).arg(0));
    let mut store: Option<InstRef> = None;
    for &block in post_order_blocks {
        for inst_ref in arena.block_iter(block) {
            let inst = arena.inst(inst_ref);
            match inst.opcode() {
                Opcode::WriteSharedU32 => {
                    let (write_base, write_offset) = shared_address(arena, inst.arg(0));
                    if write_base != base {
                        return None;
                    }
                    if write_offset == offset {
                        if store.is_some() {
                            return None;
                        }
                        store = Some(inst_ref);
                    } else if write_offset.wrapping_sub(offset).wrapping_add(3) < 7 {
                        return None; // a partial overlap
                    }
                }
                Opcode::WriteSharedU8
                | Opcode::WriteSharedU16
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
                | Opcode::SharedAtomicExchange64
                | Opcode::SharedAtomicExchange32x2 => return None,
                _ => {}
            }
        }
    }
    let store_ref = store?;
    let dom = dominance.get_or_insert_with(|| Dominance::new(arena, post_order_blocks));
    if !dom.dominates(arena, store_ref, load_ref) {
        return None;
    }
    Some(arena.inst(store_ref).arg(1))
}

fn try_get_constant(arena: &IrArena, value: Value, env: &mut dyn Environment) -> Option<u32> {
    let inst_ref = value.inst_recursive(arena);
    let inst = arena.inst(inst_ref);
    if inst.opcode() != Opcode::GetCbufU32 {
        return None;
    }
    let index = inst.arg(0);
    let offset = inst.arg(1);
    if !index.is_immediate(arena) || !offset.is_immediate(arena) {
        return None;
    }
    let index_number = index.u32(arena);
    if index_number != 1 {
        return None;
    }
    let offset_number = offset.u32(arena);
    Some(read_cbuf_cached(env, index_number, offset_number))
}

fn try_get_const_buffer(
    arena: &IrArena,
    inst_ref: InstRef,
    env: &mut dyn Environment,
    host_info: &HostTranslateInfo,
    block: BlockRef,
    mut search: Option<&mut TrackSearch>,
) -> Option<ConstBufferAddr> {
    let inst = arena.inst(inst_ref);
    match inst.opcode() {
        Opcode::BitwiseOr32 => {
            let lhs =
                track_cached(arena, inst.arg(0), env, host_info, block, search.as_deref_mut());
            let rhs = track_cached(arena, inst.arg(1), env, host_info, block, search);
            let (mut lhs, mut rhs) = match (lhs, rhs) {
                (Some(l), Some(r)) => (l, r),
                _ => return None,
            };
            if lhs.has_secondary || rhs.has_secondary {
                return None;
            }
            if lhs.count > 1 && rhs.count > 1 {
                return None;
            }
            if rhs.count > 1
                || (lhs.count == 1
                    && (lhs.shift_left > 0 || lhs.index > rhs.index || lhs.offset > rhs.offset))
            {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            return Some(ConstBufferAddr {
                index: lhs.index,
                offset: lhs.offset,
                shift_left: lhs.shift_left,
                secondary_index: rhs.index,
                secondary_offset: rhs.offset,
                secondary_shift_left: rhs.shift_left,
                dynamic_offset: lhs.dynamic_offset,
                size_shift: lhs.size_shift,
                count: lhs.count,
                has_secondary: true,
                ..ConstBufferAddr::default()
            });
        }
        Opcode::ShiftLeftLogical32 => {
            let shift = inst.arg(1);
            // A shift by 32 or more is undefined in the IR. The SHL translation emits one only on
            // the arm of a select that discards it, and constant propagation removes that arm for
            // an immediate count (FoldSelect), so no handle is computed through one; this keeps
            // the shift below 32 all the same. The search can still find the word behind it.
            if !shift.is_immediate(arena) || shift.u32(arena) >= 32 {
                return None;
            }
            let mut lhs = track_cached(arena, inst.arg(0), env, host_info, block, search);
            if let Some(addr) = &mut lhs {
                addr.shift_left = shift.u32(arena);
            }
            return lhs;
        }
        Opcode::BitwiseAnd32 => {
            let mut op1 = inst.arg(0);
            let mut op2 = inst.arg(1);
            if op1.is_immediate(arena) {
                std::mem::swap(&mut op1, &mut op2);
            }
            if !op2.is_immediate(arena) && !op1.is_immediate(arena) {
                if let Some(try_index) = try_get_constant(arena, op1, env) {
                    op1 = op2;
                    op2 = Value::U32(try_index);
                } else {
                    op2 = Value::U32(try_get_constant(arena, op2, env)?);
                }
            }
            let mut lhs = track_cached(arena, op1, env, host_info, block, search);
            if let Some(addr) = &mut lhs {
                // A zero mask has no lowest set bit: the shift came out as 32, which shifted the
                // word by its width when the handle was read. x86 and ARM hosts executed that as a
                // shift by 0, which binds the word itself; keep that. The mask is often a constant
                // buffer word read at translation, where zero can be transient (a buffer not yet
                // filled), so a zero here is not taken to mean the handle is zero.
                let mask = op2.u32(arena);
                addr.shift_left = if mask == 0 { 0 } else { mask.trailing_zeros() };
            }
            return lhs;
        }
        Opcode::CompositeExtractU32x2 => {
            let element = inst.arg(1);
            if !element.is_immediate(arena)
                || element.u32(arena) >= 2
                || inst.arg(0).is_immediate(arena)
                || arena.inst(inst.arg(0).inst_recursive(arena)).opcode() != Opcode::GetCbufU32x2
            {
                return None;
            }
            let mut base = track_cached(arena, inst.arg(0), env, host_info, block, search)?;
            if base.has_secondary || base.shift_left != 0 {
                return None;
            }
            let shifted_offset = base.offset.wrapping_add(element.u32(arena) * 4);
            if shifted_offset >= 0x10000 {
                return None;
            }
            base.offset = shifted_offset;
            return Some(base);
        }
        Opcode::GetCbufU32x2 | Opcode::GetCbufU32 => {}
        _ => return None,
    }
    let index = inst.arg(0);
    let offset = inst.arg(1);
    if !index.is_immediate(arena) {
        // Reading a bindless texture from variable indices is valid
        // but not supported here at the moment.
        return None;
    }
    if offset.is_immediate(arena) {
        return Some(ConstBufferAddr {
            index: index.u32(arena),
            offset: offset.u32(arena),
            count: 1,
            ..ConstBufferAddr::default()
        });
    }
    let offset_inst = arena.inst(offset.inst_recursive(arena));
    let mut base_offset = 0u32;
    let mut dynamic_offset = offset;
    let mut offset_shape = offset;
    match offset_inst.opcode() {
        Opcode::Phi => {
            // The offset merges an old register with the shifted index on the guarded path. Only
            // an arm this block's condition proves is a shift qualifies, and the branch-local
            // shift must not replace the dominating Phi in the sample's element index.
            let resolved = resolve_conditional_phi(arena, offset, block);
            if resolved.is_immediate(arena)
                || arena.inst(resolved.inst_recursive(arena)).opcode() != Opcode::ShiftLeftLogical32
            {
                return None;
            }
            offset_shape = resolved;
        }
        Opcode::IAdd32 => {
            if offset_inst.arg(0).is_immediate(arena) {
                base_offset = offset_inst.arg(0).u32(arena);
                dynamic_offset = offset_inst.arg(1);
            } else if offset_inst.arg(1).is_immediate(arena) {
                base_offset = offset_inst.arg(1).u32(arena);
                dynamic_offset = offset_inst.arg(0);
            } else {
                return None;
            }
            if let Some(dynamic_def) = dynamic_offset.try_inst_recursive(arena)
                && arena.inst(dynamic_def).opcode() == Opcode::Phi
            {
                let resolved = resolve_conditional_phi(arena, dynamic_offset, block);
                if !resolved.is_immediate(arena) {
                    offset_shape = resolved;
                }
            } else {
                offset_shape = dynamic_offset;
            }
        }
        Opcode::ShiftLeftLogical32 => {}
        _ => return None,
    }
    // A base offset past the 64 KiB hardware constant buffer (such as a negative signed
    // displacement combined with a larger dynamic offset) cannot be bound as a static base:
    // leave it to build_handle_program to evaluate the full offset expression.
    if base_offset >= 0x10000 {
        return None;
    }
    let size_shift = dynamic_descriptor_size_shift(arena, offset_shape);
    let sampled_limit = 1u32.max(
        host_info
            .max_per_stage_descriptor_sampled_images
            .min(host_info.max_descriptor_set_sampled_images),
    );
    let resource_limit = 1u32.max(host_info.max_per_stage_resources);
    let max_descriptors = DESCRIPTOR_MAX_COUNT.min(sampled_limit).min(resource_limit);
    Some(ConstBufferAddr {
        index: index.u32(arena),
        offset: base_offset,
        dynamic_offset,
        size_shift,
        count: dynamic_descriptor_count(base_offset, size_shift, max_descriptors)
            .min(dynamic_descriptor_index_limit(arena, offset_shape, size_shift)),
        ..ConstBufferAddr::default()
    })
}

fn make_inst(
    arena: &IrArena,
    post_order_blocks: &[BlockRef],
    dominance: &mut Option<Dominance>,
    handle_programs: &mut Vec<Vec<u32>>,
    env: &mut dyn Environment,
    block: BlockRef,
    inst_ref: InstRef,
    host_info: &HostTranslateInfo,
) -> TextureInst {
    let inst = arena.inst(inst_ref);
    let addr = if is_bindless(inst) {
        if let Some(track_addr) = track_cached(arena, inst.arg(0), env, host_info, block, None) {
            track_addr
        } else {
            // Read from a storage buffer (a handle table): computed for each draw.
            let mut code: Vec<u32> = Vec::new();
            let mut budget = 4096i32;
            let mut state = HandleBuildState::default();
            let mut built = build_handle_program(
                arena,
                post_order_blocks,
                dominance,
                &mut state,
                inst.arg(0),
                &mut code,
                &mut budget,
                block,
            ) && !state.too_deep;
            let mut too_deep = state.too_deep;
            let mut index = Value::Void;
            // Only sampled textures: an array of storage images would have every element taken
            // as written.
            let sampled = !is_storage_image_opcode(indexed_instruction(inst))
                && inst.texture_inst_info().ty() != TextureType::Buffer;
            if !built && sampled && host_info.support_handle_table_arrays {
                // Read from a table at an index each invocation reads for itself: a descriptor
                // array of the table's entries, which the shader indexes with that index.
                code.clear();
                budget = 4096;
                state.index = Value::Void;
                state.index_allowed = true;
                state.too_deep = false;
                state.depth = 0;
                state.load_depth = 0;
                state.scaled = 0;
                built = build_handle_program(
                    arena,
                    post_order_blocks,
                    dominance,
                    &mut state,
                    inst.arg(0),
                    &mut code,
                    &mut budget,
                    block,
                ) && !state.too_deep;
                too_deep = too_deep || state.too_deep;
                state.index_allowed = false;
                index = if built { state.index } else { Value::Void };
                state.index = Value::Void;
            }
            if !built {
                // Not computable for a whole draw (a handle that changes in a loop): keep the
                // earlier search through loads, which at least gives the shader a texture.
                let mut legacy_inst: Option<InstRef> = None;
                let legacy = breadth_first_search(
                    arena,
                    inst.arg(0),
                    |candidate| {
                        let found =
                            try_get_const_buffer(arena, candidate, env, host_info, block, None);
                        if found.is_some() {
                            legacy_inst = Some(candidate);
                        }
                        found
                    },
                    |operand| resolve_conditional_phi(arena, operand, block),
                );
                let Some(legacy) = legacy else {
                    throw_not_implemented(format!(
                        "Failed to track bindless texture constant buffer (stopped at {}, budget {}{})",
                        state.failure,
                        budget,
                        if too_deep { ", nested too deep" } else { "" }
                    ));
                };
                // The word the search found may be the pointer a load reads the handle through
                // (a light table's address): that binds no texture.
                let pointer_word = !reaches_outside_loads(arena, inst.arg(0), legacy_inst, block);
                return TextureInst {
                    cbuf: legacy,
                    inst: inst_ref,
                    block,
                    pointer_word,
                    sampled_as_2d: false,
                };
            }
            trim_trailing_tees(&mut code);
            let program_idx = match handle_programs.iter().position(|p| p == &code) {
                Some(idx) => idx,
                None => {
                    handle_programs.push(code);
                    handle_programs.len() - 1
                }
            };
            // The shader indexes the array with the index word, which must be defined wherever
            // the texture instruction runs; where it is not, every invocation takes the first
            // element.
            let mut count = 1u32;
            if !index.is_empty() {
                let dom = dominance.get_or_insert_with(|| Dominance::new(arena, post_order_blocks));
                if dom.dominates(arena, index.inst_recursive(arena), inst_ref) {
                    count = if env.shader_stage() == Stage::Compute {
                        COMPUTE_HANDLE_TABLE_SIZE
                    } else {
                        HANDLE_TABLE_SIZE
                    };
                }
            }
            ConstBufferAddr {
                dynamic_offset: if count > 1 { index } else { Value::Void },
                count,
                handle_program: program_idx as u32,
                ..ConstBufferAddr::default()
            }
        }
    } else {
        // The bound buffer is the bank a guest register names, and a stage has 18 constant
        // buffers: its handles and the descriptor read at draw time index the 18 with it.
        let bound_buffer = env.texture_bound_buffer();
        if bound_buffer >= Info::MAX_CBUFS as u32 {
            throw_not_implemented(format!("Out of bounds texture bound buffer {bound_buffer}"));
        }
        ConstBufferAddr {
            index: bound_buffer,
            offset: inst.arg(0).u32(arena),
            count: 1,
            ..ConstBufferAddr::default()
        }
    };
    TextureInst { cbuf: addr, inst: inst_ref, block, pointer_word: false, sampled_as_2d: false }
}

struct Descriptors<'a> {
    texture_buffer_descriptors: &'a mut TextureBufferDescriptors,
    image_buffer_descriptors: &'a mut ImageBufferDescriptors,
    texture_descriptors: &'a mut TextureDescriptors,
    image_descriptors: &'a mut ImageDescriptors,
}

impl Descriptors<'_> {
    fn add_item<D>(descriptors: &mut Vec<D>, desc: D, pred: impl Fn(&D) -> bool) -> u32 {
        if let Some(pos) = descriptors.iter().position(pred) {
            return pos as u32;
        }
        descriptors.push(desc);
        (descriptors.len() - 1) as u32
    }

    fn add_texture_buffer(&mut self, desc: TextureBufferDescriptor) -> u32 {
        Self::add_item(self.texture_buffer_descriptors, desc, |existing| {
            desc.cbuf_index == existing.cbuf_index
                && desc.cbuf_offset == existing.cbuf_offset
                && desc.shift_left == existing.shift_left
                && desc.secondary_cbuf_index == existing.secondary_cbuf_index
                && desc.secondary_cbuf_offset == existing.secondary_cbuf_offset
                && desc.secondary_shift_left == existing.secondary_shift_left
                && desc.count == existing.count
                && desc.size_shift == existing.size_shift
                && desc.has_secondary == existing.has_secondary
                && desc.handle_program == existing.handle_program
        })
    }

    fn add_image_buffer(&mut self, desc: ImageBufferDescriptor) -> u32 {
        let index = Self::add_item(self.image_buffer_descriptors, desc, |existing| {
            desc.format == existing.format
                && desc.cbuf_index == existing.cbuf_index
                && desc.cbuf_offset == existing.cbuf_offset
                && desc.count == existing.count
                && desc.size_shift == existing.size_shift
                && desc.handle_program == existing.handle_program
        });
        let entry = &mut self.image_buffer_descriptors[index as usize];
        entry.is_written |= desc.is_written;
        entry.is_read |= desc.is_read;
        entry.is_integer |= desc.is_integer;
        index
    }

    fn add_texture(&mut self, desc: TextureDescriptor) -> u32 {
        let index = Self::add_item(self.texture_descriptors, desc, |existing| {
            desc.ty == existing.ty
                && desc.is_depth == existing.is_depth
                && desc.has_secondary == existing.has_secondary
                && desc.cbuf_index == existing.cbuf_index
                && desc.cbuf_offset == existing.cbuf_offset
                && desc.shift_left == existing.shift_left
                && desc.secondary_cbuf_index == existing.secondary_cbuf_index
                && desc.secondary_cbuf_offset == existing.secondary_cbuf_offset
                && desc.secondary_shift_left == existing.secondary_shift_left
                && desc.count == existing.count
                && desc.size_shift == existing.size_shift
                && desc.handle_program == existing.handle_program
                && desc.handle_is_pointer_word == existing.handle_is_pointer_word
        });
        let entry = &mut self.texture_descriptors[index as usize];
        entry.is_multisample |= desc.is_multisample;
        entry.is_integer |= desc.is_integer;
        entry.is_descriptor_array |= desc.is_descriptor_array;
        index
    }

    fn add_image(&mut self, desc: ImageDescriptor) -> u32 {
        let index = Self::add_item(self.image_descriptors, desc, |existing| {
            desc.ty == existing.ty
                && desc.format == existing.format
                && desc.cbuf_index == existing.cbuf_index
                && desc.cbuf_offset == existing.cbuf_offset
                && desc.count == existing.count
                && desc.size_shift == existing.size_shift
                && desc.handle_program == existing.handle_program
        });
        let entry = &mut self.image_descriptors[index as usize];
        entry.is_written |= desc.is_written;
        entry.is_read |= desc.is_read;
        entry.is_integer |= desc.is_integer;
        entry.is_byte_addressed |= desc.is_byte_addressed;
        if entry.read_format.is_none() {
            entry.read_format = desc.read_format;
        }
        index
    }
}

// Keeps one of the texture descriptors that bind the same textures, as the pass adds them: a cut
// can leave an array with the elements of another descriptor of its texture, or with the single
// texture a descriptor of its own reads. Points the instructions at the descriptors kept.
fn merge_texture_descriptors(program: &mut Program) {
    let mut merged: TextureDescriptors = Vec::new();
    let mut indices = JoinedDescriptors {
        textures: Vec::with_capacity(program.info.texture_descriptors.len()),
        ..JoinedDescriptors::default()
    };
    {
        let info = &mut program.info;
        let mut descriptors = Descriptors {
            texture_buffer_descriptors: &mut info.texture_buffer_descriptors,
            image_buffer_descriptors: &mut info.image_buffer_descriptors,
            texture_descriptors: &mut merged,
            image_descriptors: &mut info.image_descriptors,
        };
        for &desc in &info.texture_descriptors {
            indices.textures.push(descriptors.add_texture(desc));
        }
    }
    if merged.len() == program.info.texture_descriptors.len() {
        return;
    }
    program.info.texture_descriptors = merged;
    remap_texture_descriptors(program, &indices);
}

// Expects the sample's descriptor to be assigned: the size query reads the same texture (and
// the same element of a descriptor array).
fn patch_image_sample_implicit_lod(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let (info, coord, arg0) = {
        let inst = arena.inst(inst_ref);
        (inst.texture_inst_info(), inst.arg(1), inst.arg(0))
    };
    let normalized = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let handle = if arg0.is_empty() { ir.imm32(0) } else { arg0 };
        let lod = ir.imm32(0);
        let skip_mips = ir.imm1(true);
        let texture_size = ir.image_query_dimension_info(handle, lod, skip_mips, info);
        let coord_x = ir.composite_extract(coord, 0);
        let size_x = ir.composite_extract(texture_size, 0);
        let size_x_f = ir.convert_u_to_f(32, 32, size_x, FpControl::default());
        let inv_x = ir.fp_recip(size_x_f);
        let norm_x = ir.fp_mul(coord_x, inv_x, FpControl::default());
        let coord_y = ir.composite_extract(coord, 1);
        let size_y = ir.composite_extract(texture_size, 1);
        let size_y_f = ir.convert_u_to_f(32, 32, size_y, FpControl::default());
        let inv_y = ir.fp_recip(size_y_f);
        let norm_y = ir.fp_mul(coord_y, inv_y, FpControl::default());
        ir.composite_construct_2(norm_x, norm_y)
    };
    arena.set_arg(inst_ref, 1, normalized);
}

const fn is_pixel_format_snorm(pixel_format: TexturePixelFormat) -> bool {
    matches!(
        pixel_format,
        TexturePixelFormat::A8B8G8R8_SNORM
            | TexturePixelFormat::R8G8_SNORM
            | TexturePixelFormat::R8_SNORM
            | TexturePixelFormat::R16G16B16A16_SNORM
            | TexturePixelFormat::R16G16_SNORM
            | TexturePixelFormat::R16_SNORM
    )
}

fn patch_texel_fetch(
    arena: &mut IrArena,
    block: BlockRef,
    inst_ref: InstRef,
    pixel_format: TexturePixelFormat,
) {
    let max_val = match pixel_format {
        TexturePixelFormat::A8B8G8R8_SNORM
        | TexturePixelFormat::R8G8_SNORM
        | TexturePixelFormat::R8_SNORM => 1.0f32 / f32::from(i8::MAX),
        TexturePixelFormat::R16G16B16A16_SNORM
        | TexturePixelFormat::R16G16_SNORM
        | TexturePixelFormat::R16_SNORM => 1.0f32 / f32::from(i16::MAX),
        _ => throw_invalid_argument("Invalid texture pixel format"),
    };
    let new_inst = Value::Inst(arena.prepend_cloned_inst(block, Some(inst_ref), inst_ref));
    let converted = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let x = ir.composite_extract(new_inst, 0);
        let y = ir.composite_extract(new_inst, 1);
        let z = ir.composite_extract(new_inst, 2);
        let w = ir.composite_extract(new_inst, 3);
        let max_value = ir.imm32_f32(max_val);
        let x_u = ir.bit_cast_u32_f32(x);
        let x_f = ir.convert_s_to_f(32, 32, x_u, FpControl::default());
        let x_out = ir.fp_mul(x_f, max_value, FpControl::default());
        let y_u = ir.bit_cast_u32_f32(y);
        let y_f = ir.convert_s_to_f(32, 32, y_u, FpControl::default());
        let y_out = ir.fp_mul(y_f, max_value, FpControl::default());
        let z_u = ir.bit_cast_u32_f32(z);
        let z_f = ir.convert_s_to_f(32, 32, z_u, FpControl::default());
        let z_out = ir.fp_mul(z_f, max_value, FpControl::default());
        let w_u = ir.bit_cast_u32_f32(w);
        let w_f = ir.convert_s_to_f(32, 32, w_u, FpControl::default());
        let w_out = ir.fp_mul(w_f, max_value, FpControl::default());
        ir.composite_construct_4(x_out, y_out, z_out, w_out)
    };
    arena.replace_uses_with(inst_ref, converted);
}

// The type texture_pass gives the texture an instruction reads, opcode being its indexed one. A
// size query carries none: it takes that of another instruction with the same handle program, or
// the one its handle reads as.
fn resolved_texture_type(
    arena: &IrArena,
    env: &mut dyn Environment,
    texture_inst: &TextureInst,
    opcode: Opcode,
    handle_program_types: &HashMap<u32, TextureType>,
) -> TextureType {
    let cbuf = &texture_inst.cbuf;
    let ty = arena.inst(texture_inst.inst).texture_inst_info().ty();
    match opcode {
        Opcode::ImageQueryDimensions => {
            if texture_inst.sampled_as_2d {
                return TextureType::Color2D;
            }
            if let Some(&program_ty) = handle_program_types.get(&cbuf.handle_program) {
                return program_ty;
            }
            read_texture_type_cached(env, cbuf)
        }
        Opcode::ImageFetch => {
            // Replace with the bound texture type only when it is a texture buffer.
            // If the instruction is 1D and the bound type is 2D, leave the code unchanged
            // and let rasterizer robustness handle it.
            if ty == TextureType::Color1D
                && read_texture_type_cached(env, cbuf) == TextureType::Buffer
            {
                return TextureType::Buffer;
            }
            ty
        }
        _ => ty,
    }
}

/// Returns the thread-local count of `track` invocations (used by unit tests).
#[must_use]
pub fn track_calls() -> u64 {
    TRACK_CALLS.with(Cell::get)
}

/// Lowers bindless and bound texture/image operations into descriptor-indexed operations,
/// collects texture/image descriptors and handle programs, and applies texture format/coord
/// workarounds.
pub fn texture_pass(
    env: &mut dyn Environment,
    program: &mut Program,
    host_info: &HostTranslateInfo,
) {
    // Reset per-pass caches.
    {
        let caches = env.caches_mut();
        caches.cbuf_word_cache.clear();
        caches.handle_cache.clear();
        caches.track_cache.clear();
    }
    let mut to_replace: Vec<TextureInst> = Vec::with_capacity(24);
    let mut dominance: Option<Dominance> = None;
    {
        let arena = &program.arena;
        let post_order_blocks = &program.post_order_blocks;
        let handle_programs = &mut program.info.handle_programs;
        for &block in post_order_blocks {
            env.caches_mut().track_cache.clear();
            for inst_ref in arena.block_iter(block) {
                if !is_texture_instruction(arena.inst(inst_ref)) {
                    continue;
                }
                to_replace.push(make_inst(
                    arena,
                    post_order_blocks,
                    &mut dominance,
                    handle_programs,
                    env,
                    block,
                    inst_ref,
                    host_info,
                ));
            }
        }
    }
    // Sort instructions to visit textures by constant buffer index, then by offset.
    to_replace.sort_by(|a, b| {
        a.cbuf.index.cmp(&b.cbuf.index).then_with(|| a.cbuf.offset.cmp(&b.cbuf.offset))
    });
    let mut has_last_is_integer = false;
    let mut last_cbuf_index = 0u32;
    let mut last_cbuf_offset = 0u32;
    let mut last_is_integer = false;
    let mut is_texture_pixel_format_integer =
        |env: &mut dyn Environment, cbuf_addr: &ConstBufferAddr| -> bool {
            if cbuf_addr.handle_program != u32::MAX {
                // Every handle program is at cbuf 0 offset 0: the cache below cannot tell them apart.
                return is_texture_pixel_format_integer_cached(env, cbuf_addr);
            }
            if has_last_is_integer
                && last_cbuf_index == cbuf_addr.index
                && last_cbuf_offset == cbuf_addr.offset
            {
                return last_is_integer;
            }
            last_is_integer = is_texture_pixel_format_integer_cached(env, cbuf_addr);
            last_cbuf_index = cbuf_addr.index;
            last_cbuf_offset = cbuf_addr.offset;
            has_last_is_integer = true;
            last_is_integer
        };

    // A handle program has no descriptor to read a type from, and ImageQueryDimensions carries
    // none: it takes the type of another instruction using the same handle.
    let mut handle_program_types: HashMap<u32, TextureType> = HashMap::new();
    for texture_inst in &to_replace {
        let inst = program.arena.inst(texture_inst.inst);
        let opcode = indexed_instruction(inst);
        if texture_inst.cbuf.handle_program != u32::MAX
            && opcode != Opcode::ImageQueryDimensions
            && !is_storage_image_opcode(opcode)
        {
            handle_program_types
                .entry(texture_inst.cbuf.handle_program)
                .or_insert_with(|| inst.texture_inst_info().ty());
        }
    }
    if env.is_native_program() {
        let mut begin = 0usize;
        while begin < to_replace.len() {
            let base_index = to_replace[begin].cbuf.index;
            let base_offset = to_replace[begin].cbuf.offset;
            let mut end = begin;
            while end < to_replace.len()
                && to_replace[end].cbuf.index == base_index
                && to_replace[end].cbuf.offset == base_offset
            {
                end += 1;
            }
            let mut sampled_as_2d = false;
            for item in &to_replace[begin..end] {
                let inst = program.arena.inst(item.inst);
                let op = inst.opcode();
                if op == Opcode::BoundImageSampleImplicitLod
                    || op == Opcode::BoundImageSampleExplicitLod
                {
                    sampled_as_2d = inst.texture_inst_info().ty() == TextureType::Color2D;
                    if !sampled_as_2d {
                        break;
                    }
                }
            }
            if sampled_as_2d {
                for item in &mut to_replace[begin..end] {
                    if program.arena.inst(item.inst).opcode() == Opcode::BoundImageQueryDimensions
                        && get_texture_handle_cached(env, &item.cbuf) == 0
                        && read_texture_type_cached(env, &item.cbuf) == TextureType::Color1D
                    {
                        item.sampled_as_2d = true;
                    }
                }
            }
            begin = end;
        }
    }
    let dynamic_arrays = dynamic_sampled_texture_array_count(
        &program.arena,
        env,
        &to_replace,
        &handle_program_types,
    );
    let sampled_dynamic_cap = dynamic_sampled_texture_cap(&program.info, host_info, dynamic_arrays);

    for texture_inst in &to_replace {
        let inst_ref = texture_inst.inst;
        let indexed_op = indexed_instruction(program.arena.inst(inst_ref));
        program.arena.replace_opcode(inst_ref, indexed_op);

        let cbuf = texture_inst.cbuf;
        let mut flags = program.arena.inst(inst_ref).texture_inst_info();
        let mut is_multisample = false;
        let mut is_rect_sample = false;
        match indexed_op {
            Opcode::ImageQueryDimensions => {
                flags.set_ty(resolved_texture_type(
                    &program.arena,
                    env,
                    texture_inst,
                    indexed_op,
                    &handle_program_types,
                ));
                program.arena.inst_mut(inst_ref).set_texture_inst_info(flags);
            }
            Opcode::ImageSampleImplicitLod => {
                if flags.ty() == TextureType::Color2D {
                    // Normalized once the descriptor is known (below).
                    is_rect_sample =
                        read_texture_type_cached(env, &cbuf) == TextureType::Color2DRect;
                }
            }
            Opcode::ImageFetch => {
                if matches!(
                    flags.ty(),
                    TextureType::Color2D | TextureType::Color2DRect | TextureType::ColorArray2D
                ) {
                    is_multisample = !program.arena.inst(inst_ref).arg(4).is_empty();
                } else {
                    program.arena.set_arg(inst_ref, 4, Value::Void);
                }
                flags.set_ty(resolved_texture_type(
                    &program.arena,
                    env,
                    texture_inst,
                    indexed_op,
                    &handle_program_types,
                ));
            }
            _ => {}
        }

        let size_shift = descriptor_size_shift(&cbuf);
        let mut count = cbuf.count;
        let index = if is_storage_image_opcode(indexed_op) {
            if cbuf.has_secondary {
                throw_not_implemented("Unexpected separate sampler");
            }
            let is_written = indexed_op != Opcode::ImageRead;
            let is_read = indexed_op != Opcode::ImageWrite;
            if flags.image_byte_address() {
                if indexed_op != Opcode::ImageWrite
                    || flags.image_format() != ImageFormat::R32_UINT
                    || flags.ty() != TextureType::Color2D
                    || count != 1
                    || cbuf.handle_program != u32::MAX
                {
                    throw_not_implemented("Byte-addressed image store descriptor mode");
                }
                let pixel_format = read_texture_pixel_format_cached(env, &cbuf);
                let texture_type = read_texture_type_cached(env, &cbuf);
                let packed_r16 = host_info.support_byte_addressed_r16
                    && pixel_format == TexturePixelFormat::R16_FLOAT
                    && env.has_native_instructions()
                    && program.stage == Stage::Compute;
                if (!is_byte_addressed_32bit_color_format(pixel_format) && !packed_r16)
                    || (texture_type != TextureType::Color2D
                        && texture_type != TextureType::Color2DRect)
                {
                    let raw_handle = get_texture_handle_cached(env, &cbuf);
                    throw_not_implemented(format!(
                        "Byte-addressed B32 image store format {pixel_format:?} type {texture_type:?} cbuf {} offset {:#x} raw_handle {raw_handle:#010x}",
                        cbuf.index, cbuf.offset
                    ));
                }
                let coords = program.arena.inst(inst_ref).arg(1);
                let new_coords = {
                    let mut ir =
                        IREmitter::at(&mut program.arena, texture_inst.block, Some(inst_ref));
                    let x = ir.composite_extract(coords, 0);
                    let y = ir.composite_extract(coords, 1);
                    let shift = ir.imm32(2);
                    let shifted_x = ir.shift_right_arithmetic(x, shift);
                    ir.composite_construct_2(shifted_x, y)
                };
                program.arena.set_arg(inst_ref, 1, new_coords);
            }
            let is_integer =
                flags.image_byte_address() || is_texture_pixel_format_integer(env, &cbuf);
            let mut read_format = None;
            if host_info.needs_typeless_read_formats
                && indexed_op == Opcode::ImageRead
                && flags.image_format() == ImageFormat::Typeless
                && flags.ty() != TextureType::Buffer
                && cbuf.handle_program == u32::MAX
            {
                let bound = read_texture_pixel_format_cached(env, &cbuf);
                read_format =
                    typeless_read_format(bound, host_info.support_storage_image_extended_formats);
            }
            let mut descriptors = Descriptors {
                texture_buffer_descriptors: &mut program.info.texture_buffer_descriptors,
                image_buffer_descriptors: &mut program.info.image_buffer_descriptors,
                texture_descriptors: &mut program.info.texture_descriptors,
                image_descriptors: &mut program.info.image_descriptors,
            };
            if flags.ty() == TextureType::Buffer {
                descriptors.add_image_buffer(ImageBufferDescriptor {
                    format: flags.image_format(),
                    is_written,
                    is_read,
                    is_integer,
                    cbuf_index: cbuf.index,
                    cbuf_offset: cbuf.offset,
                    count,
                    size_shift,
                    handle_program: cbuf.handle_program,
                })
            } else {
                descriptors.add_image(ImageDescriptor {
                    ty: flags.ty(),
                    format: flags.image_format(),
                    is_written,
                    is_read,
                    is_integer,
                    cbuf_index: cbuf.index,
                    cbuf_offset: cbuf.offset,
                    count,
                    size_shift,
                    is_byte_addressed: flags.image_byte_address(),
                    handle_program: cbuf.handle_program,
                    read_format,
                })
            }
        } else if flags.ty() == TextureType::Buffer {
            let mut descriptors = Descriptors {
                texture_buffer_descriptors: &mut program.info.texture_buffer_descriptors,
                image_buffer_descriptors: &mut program.info.image_buffer_descriptors,
                texture_descriptors: &mut program.info.texture_descriptors,
                image_descriptors: &mut program.info.image_descriptors,
            };
            descriptors.add_texture_buffer(TextureBufferDescriptor {
                has_secondary: cbuf.has_secondary,
                cbuf_index: cbuf.index,
                cbuf_offset: cbuf.offset,
                shift_left: cbuf.shift_left,
                secondary_cbuf_index: cbuf.secondary_index,
                secondary_cbuf_offset: cbuf.secondary_offset,
                secondary_shift_left: cbuf.secondary_shift_left,
                count,
                size_shift,
                handle_program: cbuf.handle_program,
            })
        } else {
            count = count.min(sampled_dynamic_cap);
            // Depth-compare sampling returns a float in Vulkan, so its image must be float
            // even when a garbage or unknown descriptor reads as an integer format.
            let is_integer = !flags.is_depth() && is_texture_pixel_format_integer(env, &cbuf);
            let idx = {
                let mut descriptors = Descriptors {
                    texture_buffer_descriptors: &mut program.info.texture_buffer_descriptors,
                    image_buffer_descriptors: &mut program.info.image_buffer_descriptors,
                    texture_descriptors: &mut program.info.texture_descriptors,
                    image_descriptors: &mut program.info.image_descriptors,
                };
                descriptors.add_texture(TextureDescriptor {
                    ty: flags.ty(),
                    is_depth: flags.is_depth(),
                    is_multisample,
                    is_integer,
                    has_secondary: cbuf.has_secondary,
                    cbuf_index: cbuf.index,
                    cbuf_offset: cbuf.offset,
                    shift_left: cbuf.shift_left,
                    secondary_cbuf_index: cbuf.secondary_index,
                    secondary_cbuf_offset: cbuf.secondary_offset,
                    secondary_shift_left: cbuf.secondary_shift_left,
                    count,
                    // One element has no stride (see cap_texture_arrays).
                    size_shift: if count > 1 { size_shift } else { DESCRIPTOR_SIZE_SHIFT },
                    handle_program: cbuf.handle_program,
                    is_descriptor_array: cbuf.count > 1,
                    handle_is_pointer_word: texture_inst.pointer_word,
                })
            };
            if texture_inst.pointer_word
                && !program.info.storage_buffers_descriptors.iter().any(|storage| {
                    storage.cbuf_index == cbuf.index
                        && cbuf.offset >= storage.cbuf_offset
                        && cbuf.offset - storage.cbuf_offset < 8
                })
            {
                program.info.binds_unmapped_pointer_word = true;
            }
            flags.set_is_integer(is_integer);
            idx
        };

        flags.set_descriptor_index(index);
        program.arena.inst_mut(inst_ref).set_texture_inst_info(flags);

        if count > 1 {
            let clamped = {
                let mut ir = IREmitter::at(&mut program.arena, texture_inst.block, Some(inst_ref));
                let element = if size_shift != 0 {
                    let shift = ir.imm32(size_shift);
                    ir.shift_right_logical(cbuf.dynamic_offset, shift)
                } else {
                    cbuf.dynamic_offset
                };
                let max_idx = ir.imm32(count - 1);
                ir.umin(element, max_idx)
            };
            program.arena.set_arg(inst_ref, 0, clamped);
        } else {
            program.arena.set_arg(inst_ref, 0, Value::Void);
        }

        if is_rect_sample {
            patch_image_sample_implicit_lod(&mut program.arena, texture_inst.block, inst_ref);
        }

        if !host_info.support_snorm_render_buffer
            && indexed_op == Opcode::ImageFetch
            && flags.ty() == TextureType::Buffer
        {
            let pixel_format = read_texture_pixel_format_cached(env, &cbuf);
            if is_pixel_format_snorm(pixel_format) {
                patch_texel_fetch(&mut program.arena, texture_inst.block, inst_ref, pixel_format);
            }
        }
    }
}

/// Shrinks sampled texture arrays in `program` so the stage fits within `host_info` limits.
pub fn limit_sampled_texture_arrays(program: &mut Program, host_info: &HostTranslateInfo) {
    // Arrays a cap (the pass's, or this one's for a half of a joined stage) has cut to a single
    // element count too: the stage must still fit with them.
    let arrays = program
        .info
        .texture_descriptors
        .iter()
        .filter(|desc| is_texture_descriptor_array(desc))
        .count() as u32;
    if arrays == 0 {
        return;
    }
    let buffers_and_images = num_descriptors(&program.info.constant_buffer_descriptors)
        + num_descriptors(&program.info.storage_buffers_descriptors)
        + num_descriptors(&program.info.image_descriptors)
        + num_descriptors(&program.info.image_buffer_descriptors);
    // Textures are combined image samplers, counted as samplers too; texel buffers are not.
    let fit = |samplers: u32, sampled: u32| -> bool {
        sampled <= host_info.max_per_stage_descriptor_sampled_images
            && sampled <= host_info.max_descriptor_set_sampled_images
            && samplers <= host_info.max_per_stage_descriptor_samplers
            && samplers <= host_info.max_descriptor_set_samplers
            && sampled + buffers_and_images <= host_info.max_per_stage_resources
    };
    let original_samplers = num_descriptors(&program.info.texture_descriptors);
    if fit(
        original_samplers,
        original_samplers + num_descriptors(&program.info.texture_buffer_descriptors),
    ) {
        return;
    }
    let cap = dynamic_sampled_texture_cap(&program.info, host_info, arrays);
    cap_texture_arrays(program, cap);
    let samplers = num_descriptors(&program.info.texture_descriptors);
    let sampled = samplers + num_descriptors(&program.info.texture_buffer_descriptors);
    if !fit(samplers, sampled) {
        throw_not_implemented(format!(
            "Texture arrays exceed descriptor limits: samplers={samplers}, sampled={sampled}, resources={}",
            sampled + buffers_and_images
        ));
    }
}

/// Shrinks sampled texture arrays across all stages of a pipeline to fit within descriptor-set
/// sampler and sampled-image limits.
pub fn limit_pipeline_sampled_texture_arrays(
    programs: &mut [&mut Program],
    host_info: &HostTranslateInfo,
) {
    let textures = PipelineTextures::new(programs);
    if textures.arrays == 0 || textures.fit(host_info) {
        return;
    }
    let budget = host_info.max_descriptor_set_samplers.saturating_sub(textures.fixed_samplers).min(
        host_info.max_descriptor_set_sampled_images.saturating_sub(textures.fixed_sampled_images),
    );
    let cap = 1u32.max(budget / textures.arrays);
    for program in programs.iter_mut() {
        cap_texture_arrays(program, cap);
    }
    let capped = PipelineTextures::new(programs);
    if !capped.fit(host_info) {
        throw_not_implemented(format!(
            "Texture arrays exceed the pipeline's descriptor limits: samplers={}, sampled={}",
            capped.samplers, capped.sampled_images
        ));
    }
}

/// Shrinks sampled texture arrays across programs that share one host stage (such as dual vertex
/// programs), accounting for their combined non-sampled resources and `auxiliary_resources`.
pub fn limit_shared_stage_sampled_texture_arrays(
    programs: &mut [&mut Program],
    host_info: &HostTranslateInfo,
    auxiliary_resources: u32,
) {
    let mut other_resources = auxiliary_resources;
    for program in programs.iter() {
        let info = &program.info;
        other_resources += num_descriptors(&info.constant_buffer_descriptors)
            + num_descriptors(&info.storage_buffers_descriptors)
            + num_descriptors(&info.image_buffer_descriptors)
            + num_descriptors(&info.image_descriptors);
    }
    // The pipeline limiter already counts every texture array and texel buffer across programs.
    // Give it the budget of their shared host stage, after the non-sampled resources.
    let mut shared = *host_info;
    shared.max_descriptor_set_samplers =
        host_info.max_descriptor_set_samplers.min(host_info.max_per_stage_descriptor_samplers);
    shared.max_descriptor_set_sampled_images = host_info
        .max_descriptor_set_sampled_images
        .min(host_info.max_per_stage_descriptor_sampled_images)
        .min(host_info.max_per_stage_resources.saturating_sub(other_resources));
    limit_pipeline_sampled_texture_arrays(programs, &shared);
}

/// Merges texture, image, and handle-program descriptors from `source` into `base`, remapping
/// handle-program storage bindings via `storage_bindings`, and returns the descriptor index map.
pub fn join_texture_info(
    base: &mut Info,
    source: &mut Info,
    storage_bindings: &[u32],
) -> JoinedDescriptors {
    base.requires_coherent_image_memory |= source.requires_coherent_image_memory;
    base.binds_unmapped_pointer_word |= source.binds_unmapped_pointer_word;
    // The handle programs of source join those of base (once each, as the pass keeps them),
    // reading its storage buffers at their bindings in base.
    let mut program_index = Vec::with_capacity(source.handle_programs.len());
    for src_code in &source.handle_programs {
        let mut code = src_code.clone();
        let mut pc = 0usize;
        while pc < code.len() {
            let Some(op) = HandleOp::from_u32(code[pc]) else {
                break;
            };
            pc += 1;
            if op == HandleOp::Storage && pc < code.len() {
                let binding = code[pc] as usize;
                if binding < storage_bindings.len() {
                    code[pc] = storage_bindings[binding];
                }
            }
            pc += handle_operands(op);
        }
        let idx = match base.handle_programs.iter().position(|p| p == &code) {
            Some(pos) => pos,
            None => {
                base.handle_programs.push(code);
                base.handle_programs.len() - 1
            }
        };
        program_index.push(idx as u32);
    }

    let mut descriptors = Descriptors {
        texture_buffer_descriptors: &mut base.texture_buffer_descriptors,
        image_buffer_descriptors: &mut base.image_buffer_descriptors,
        texture_descriptors: &mut base.texture_descriptors,
        image_descriptors: &mut base.image_descriptors,
    };
    let mut joined = JoinedDescriptors::default();

    for &desc in &source.texture_buffer_descriptors {
        let mut desc = desc;
        if desc.handle_program != u32::MAX {
            desc.handle_program = program_index[desc.handle_program as usize];
        }
        joined.texture_buffers.push(descriptors.add_texture_buffer(desc));
    }
    for &desc in &source.image_buffer_descriptors {
        let mut desc = desc;
        if desc.handle_program != u32::MAX {
            desc.handle_program = program_index[desc.handle_program as usize];
        }
        joined.image_buffers.push(descriptors.add_image_buffer(desc));
    }
    for &desc in &source.texture_descriptors {
        let mut desc = desc;
        if desc.handle_program != u32::MAX {
            desc.handle_program = program_index[desc.handle_program as usize];
        }
        joined.textures.push(descriptors.add_texture(desc));
    }
    for &desc in &source.image_descriptors {
        let mut desc = desc;
        if desc.handle_program != u32::MAX {
            desc.handle_program = program_index[desc.handle_program as usize];
        }
        joined.images.push(descriptors.add_image(desc));
    }
    joined
}

/// Remaps descriptor indices on all texture, image, and rescaling query instructions in `program`.
pub fn remap_texture_descriptors(program: &mut Program, descriptors: &JoinedDescriptors) {
    let remap = |indices: &[u32], index: u32| -> u32 {
        indices.get(index as usize).copied().unwrap_or(index)
    };
    for &block in &program.post_order_blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            cur = program.arena.inst(inst_ref).next;
            let opcode = program.arena.inst(inst_ref).opcode();
            if matches!(opcode, Opcode::IsTextureScaled | Opcode::IsImageScaled) {
                // The rescaling pass's test of a descriptor, which the pipeline's rescaling bits
                // number as the texture and image descriptors are.
                let arg0 = program.arena.inst(inst_ref).arg(0);
                if arg0.is_immediate(&program.arena) {
                    let indices = if opcode == Opcode::IsTextureScaled {
                        &descriptors.textures
                    } else {
                        &descriptors.images
                    };
                    let mapped = remap(indices, arg0.u32(&program.arena));
                    program.arena.set_arg(inst_ref, 0, Value::U32(mapped));
                }
                continue;
            }
            let is_image = is_storage_image_opcode(opcode);
            if !is_image && !is_sampled_image_opcode(opcode) {
                continue;
            }
            // The lists the texture pass took the descriptor from.
            let mut flags = program.arena.inst(inst_ref).texture_inst_info();
            let is_buffer = flags.ty() == TextureType::Buffer;
            let indices = if is_image {
                if is_buffer { &descriptors.image_buffers } else { &descriptors.images }
            } else if is_buffer {
                &descriptors.texture_buffers
            } else {
                &descriptors.textures
            };
            flags.set_descriptor_index(remap(indices, flags.descriptor_index()));
            program.arena.inst_mut(inst_ref).set_texture_inst_info(flags);
        }
    }
}
