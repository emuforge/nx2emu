//! The adapter between Lichii's shader recompiler and `crates/nx2-shader`: `Shader::Maxwell::TranslateProgram`
//! (`shader_recompiler/frontend/maxwell/translate_program.cpp`) and `Shader::Backend::SPIRV::EmitSPIRV`, with
//! `shader_recompiler/frontend/ir/program.h`.
//!
//! Lichii translates a program once and emits it for each fixed state. nx2-shader does both in one step. So
//! [`translate_program`] runs it to learn what the program uses, writes down every answer of the environment, and fills
//! [`Info`]; [`emit_spirv`] runs it again over those answers, with what [`RuntimeInfo`] says about the stages around it, and
//! gives the bindings Lichii's numbers.
//!
//! What the pipelines read and nx2-shader does not give:
//! - Tessellation and geometry programs are refused by it.
//! - `Info`: `interpolation` and the system values come from the program's header. `loads_indexed_attributes`,
//!   `position_on_far_plane`, `binds_unmapped_pointer_word`, secondary handles,
//!   `is_bindless_cbuf`, `write_extent`, `is_multisample`, `demoted_conditional_barrier`, `orders_warp_shared_memory` and
//!   the coherent flags keep their defaults. An image always counts as read.
//! - `RuntimeInfo`: see [`unsupported_runtime_info`], which says so in the log when a pipeline needs one of them.
//!
//! `RescalingPass`, `PositionPass` and `BlitConstantsPass` are done by nx2-shader (`spirv/rescaling.rs` and
//! `spirv/render_area.rs` there).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use nx2_shader::isa::{self, Field, Value};
use nx2_shader::{
    AlphaTest, Comparison, ComputeSizes, DetailedTranslation, HostProfile, Prepared, Rescaling,
    Resource, TexelKind, TextureKind, Translation,
};

use super::log::log_warning;
use super::shader_info::{
    Attribute, AttributeType, Bindings, CompareFunction, ConstantBufferDescriptor,
    HostTranslateInfo, ImageBufferDescriptor, ImageDescriptor, Info, Interpolation, MeshInfo,
    Profile, RuntimeInfo, Stage, StorageBufferDescriptor, TextureBufferDescriptor,
    TextureDescriptor, TextureType, is_separate_texture_array, num_descriptors,
};
use super::{
    Environment, NATIVE_HEADER_SIZE, OutputTopology, ProgramHeader, ShaderError, ShaderResult,
};
use crate::common::settings::{self, ResolutionScalingInfo};
use crate::surface::{PixelFormat, is_pixel_format_signed_integer};

/// `Shader::IR::Program`
#[derive(Clone, Debug, Default)]
pub struct Program {
    pub info: Info,
    pub stage: Stage,
    pub workgroup_size: [u32; 3],
    pub output_topology: OutputTopology,
    pub output_vertices: u32,
    pub invocations: u32,
    pub local_memory_size: u32,
    pub shared_memory_size: u32,
    pub is_geometry_passthrough: bool,
    pub mesh: MeshInfo,
    /// What stands for `syntax_list` and `blocks`: all that emitting reads
    pub body: Option<Arc<Body>>,
}

/// The answers a translation got, for running it again
#[derive(Debug, Default)]
pub struct Body {
    header: ProgramHeader,
    instructions: BTreeMap<u32, Option<u128>>,
    constants: BTreeMap<(u32, u32), Option<u32>>,
    textures: BTreeMap<u32, Option<(TextureKind, TexelKind)>>,
    pointers: BTreeMap<(u32, u32), bool>,
    indirect_pointers: BTreeMap<(u32, u32, u32), bool>,
    null_pointers: BTreeMap<(u32, u32), bool>,
    compute: ComputeSizes,
    mesh: [u32; 3],
    primitive_header: Option<[u32; 32]>,
    support_float16: bool,
    /// `ReadViewportTransformState` is 0 for a vertex program
    is_in_pixels: bool,
    /// Cached lifted IR and resolved pointers so `emit_spirv` skips re-decoding and re-lifting.
    prepared: Option<Prepared>,
}

impl Program {
    /// `IrBytes` of the pipeline cache, of the recorded answers that stand for the IR here
    #[must_use]
    pub fn ir_bytes(&self) -> u64 {
        let Some(body) = &self.body else {
            return 0;
        };
        // A map keeps at least half of its room filled.
        let bytes = body.instructions.len() * size_of::<(u32, Option<u128>)>()
            + body.constants.len() * size_of::<((u32, u32), Option<u32>)>()
            + body.textures.len() * size_of::<(u32, Option<(TextureKind, TexelKind)>)>()
            + body.pointers.len() * size_of::<((u32, u32), bool)>()
            + body.indirect_pointers.len() * size_of::<((u32, u32, u32), bool)>()
            + body.null_pointers.len() * size_of::<((u32, u32), bool)>();
        (size_of::<Body>() + bytes * 2) as u64
    }
}

fn nx2_stage(stage: Stage) -> nx2_shader::Stage {
    match stage {
        Stage::VertexA | Stage::VertexB => nx2_shader::Stage::Vertex,
        Stage::TessellationControl => nx2_shader::Stage::TessellationControl,
        Stage::TessellationEval => nx2_shader::Stage::TessellationEvaluation,
        Stage::Geometry => nx2_shader::Stage::Geometry,
        Stage::Fragment => nx2_shader::Stage::Fragment,
        Stage::Compute => nx2_shader::Stage::Compute,
        Stage::Task => nx2_shader::Stage::Task,
        Stage::Mesh => nx2_shader::Stage::Mesh,
    }
}

fn texture_kind(kind: TextureType) -> TextureKind {
    match kind {
        TextureType::Color1D => TextureKind::D1,
        TextureType::ColorArray1D => TextureKind::D1Array,
        TextureType::Color2D => TextureKind::D2,
        TextureType::Color2DRect => TextureKind::D2Rect,
        TextureType::ColorArray2D => TextureKind::D2Array,
        TextureType::Color3D => TextureKind::D3,
        TextureType::ColorCube => TextureKind::Cube,
        TextureType::ColorArrayCube => TextureKind::CubeArray,
        TextureType::Buffer => TextureKind::Buffer,
    }
}

fn texture_type(kind: TextureKind) -> TextureType {
    match kind {
        TextureKind::D1 => TextureType::Color1D,
        TextureKind::D1Array => TextureType::ColorArray1D,
        TextureKind::D2 => TextureType::Color2D,
        TextureKind::D2Rect => TextureType::Color2DRect,
        TextureKind::D2Array => TextureType::ColorArray2D,
        TextureKind::D3 => TextureType::Color3D,
        TextureKind::Cube => TextureType::ColorCube,
        TextureKind::CubeArray => TextureType::ColorArrayCube,
        TextureKind::Buffer => TextureType::Buffer,
    }
}

/// The bank that the root tables are read from, and root table 0 is at its start.
const FIRST_ROOT_TABLE: u8 = 17;

/// Banks 24-31 are NVN2's 256-byte root tables (Maxwell3D::RootTables). The pipelines have 18 banks,
/// so they are read from bank 17, which games never bind, one after another: bank 24 + n at
/// byte n * 256. A direct offset past its table is rejected. An indexed form's offset is a signed
/// displacement, so the displacement plus the table's base must stay at most 0x7fff.
///
/// From `frontend/ampere/lower_to_maxwell.h`. Every operand in a constant buffer has its offset in
/// bits 38 to 53 and its bank in bits 54 to 58, so the bits of the instruction are changed before
/// nx2-shader sees them.
fn lower_root_table(bits: u128) -> ShaderResult<u128> {
    const TABLES: u8 = 24;
    let Ok(instruction) = isa::decode(bits) else {
        return Ok(bits); // Refused by the translation, with a reason
    };
    let fields = [Field::A, Field::B, Field::C, Field::Constant, Field::Handle];
    let operand = fields.into_iter().find_map(|field| match instruction.source(field)?.value {
        Value::Constant { bank, offset } if bank >= TABLES => Some((field, bank, offset)),
        _ => None,
    });
    let Some((field, bank, offset)) = operand else {
        return Ok(bits);
    };
    let base = u32::from(bank - TABLES) * 256;
    let indexed = field == Field::Constant && instruction.has(Field::A);
    let in_range =
        if indexed { i32::from(offset as i16) + base as i32 <= 0x7fff } else { offset < 256 };
    if !in_range {
        return Err(ShaderError::NotImplemented(format!(
            "Root table {} is read past its end at {offset:#x}",
            bank - TABLES
        )));
    }
    let raw_offset = (bits >> 38) as u32 & 0xffff;
    let cleared = bits & !(0x1f_ffff << 38);
    Ok(cleared
        | u128::from((raw_offset + base) & 0xffff) << 38
        | u128::from(FIRST_ROOT_TABLE) << 54)
}

/// The environment as nx2-shader asks it, and a record of its answers. nx2-shader takes no errors
/// from it, so the first one is kept.
struct Recording<'a> {
    env: &'a mut dyn Environment,
    body: Body,
    error: Option<ShaderError>,
}

impl Recording<'_> {
    fn keep<T>(&mut self, result: ShaderResult<T>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.error.get_or_insert(error);
                None
            }
        }
    }

    fn read_instruction(&mut self, offset: u32) -> ShaderResult<Option<u128>> {
        let header = if self.env.shader_stage() == Stage::Compute { 0 } else { NATIVE_HEADER_SIZE };
        let address = self.env.start_address() + header + offset;
        let end = size_of_val(self.env.code()) as u32;
        if address.checked_add(16).is_none_or(|last| last > end) {
            return Ok(None);
        }
        let low = self.env.read_instruction(address)?;
        let high = self.env.read_instruction(address + 8)?;
        let bits = lower_root_table(u128::from(high) << 64 | u128::from(low))?;
        if self.env.has_hle_macro_state() {
            self.ask_replacements(bits);
        }
        Ok(Some(bits))
    }

    /// The constants that stand for a macro's draw parameters. nx2-shader reads them as what the
    /// constant buffer holds.
    fn ask_replacements(&mut self, bits: u128) {
        let Ok(instruction) = isa::decode(bits) else {
            return;
        };
        for field in [Field::A, Field::B, Field::C, Field::Constant] {
            if let Some(isa::Source { value: Value::Constant { bank, offset }, .. }) =
                instruction.source(field)
                && let Some(value) = self.env.get_replace_const_buffer(bank.into(), offset.into())
            {
                static WARNINGS: AtomicU32 = AtomicU32::new(0);
                if WARNINGS.fetch_add(1, Ordering::Relaxed) < 8 {
                    log_warning!(
                        "nx2-shader has no replacement of c[{bank}][{offset:#x}] by {value:?}"
                    );
                }
            }
        }
    }

    fn read_texture(&mut self, handle: u32) -> ShaderResult<(TextureKind, TexelKind)> {
        let kind = texture_kind(self.env.read_texture_type(handle)?);
        let texels = if self.env.is_texture_pixel_format_integer(handle)? {
            let format = PixelFormat::from_number(self.env.read_texture_pixel_format(handle)?.0);
            if is_pixel_format_signed_integer(format) { TexelKind::Sint } else { TexelKind::Uint }
        } else {
            TexelKind::Float
        };
        Ok((kind, texels))
    }
}

impl nx2_shader::Environment for Recording<'_> {
    fn header(&self) -> &[u32; 32] {
        &self.body.header.raw
    }

    fn instruction(&mut self, offset: u32) -> Option<u128> {
        if let Some(bits) = self.body.instructions.get(&offset) {
            return *bits;
        }
        let read = self.read_instruction(offset);
        let bits = self.keep(read).flatten();
        self.body.instructions.insert(offset, bits);
        bits
    }

    fn constant(&mut self, bank: u32, offset: u32) -> Option<u32> {
        if let Some(value) = self.body.constants.get(&(bank, offset)) {
            return *value;
        }
        let read = self.env.read_cbuf_value(bank, offset);
        let value = self.keep(read);
        self.body.constants.insert((bank, offset), value);
        value
    }

    fn texture(&mut self, handle: u32) -> Option<(TextureKind, TexelKind)> {
        if let Some(texture) = self.body.textures.get(&handle) {
            return *texture;
        }
        let read = self.read_texture(handle);
        let texture = self.keep(read);
        self.body.textures.insert(handle, texture);
        texture
    }

    fn is_pointer(&mut self, bank: u32, offset: u32) -> bool {
        if let Some(answer) = self.body.pointers.get(&(bank, offset)) {
            return *answer;
        }
        let read = self.env.is_cbuf_storage_buffer_pointer(bank, offset);
        let answer = self.keep(read).unwrap_or(false);
        self.body.pointers.insert((bank, offset), answer);
        answer
    }

    fn is_indirect_pointer(&mut self, bank: u32, offset: u32, indirect: u32) -> bool {
        if let Some(answer) = self.body.indirect_pointers.get(&(bank, offset, indirect)) {
            return *answer;
        }
        let read = self.env.is_cbuf_indirect_storage_buffer_pointer(bank, offset, indirect);
        let answer = self.keep(read).unwrap_or(false);
        self.body.indirect_pointers.insert((bank, offset, indirect), answer);
        answer
    }

    fn is_null_pointer(&mut self, bank: u32, offset: u32) -> bool {
        if let Some(answer) = self.body.null_pointers.get(&(bank, offset)) {
            return *answer;
        }
        let answer = self.env.null_storage_pointer_slots().contains(&(bank, offset));
        self.body.null_pointers.insert((bank, offset), answer);
        answer
    }

    fn compute(&self) -> ComputeSizes {
        self.body.compute
    }

    fn mesh(&self) -> [u32; 3] {
        self.body.mesh
    }

    fn primitive_header(&self) -> Option<[u32; 32]> {
        self.body.primitive_header
    }

    fn is_in_pixels(&mut self) -> bool {
        self.body.is_in_pixels
    }

    fn blit_constants(&mut self) -> Option<u8> {
        Some(FIRST_ROOT_TABLE)
    }
}

/// The recorded answers, and those of the runtime info
struct Replaying<'a> {
    body: &'a Body,
    runtime_info: &'a RuntimeInfo,
    stage: Stage,
    missing: Option<String>,
}

impl Replaying<'_> {
    fn recorded<T: Copy>(
        &mut self,
        answer: Option<&T>,
        what: impl FnOnce() -> String,
    ) -> Option<T> {
        if answer.is_none() {
            self.missing.get_or_insert_with(what);
        }
        answer.copied()
    }
}

fn texel_kind(kind: AttributeType) -> TexelKind {
    match kind {
        AttributeType::SignedInt => TexelKind::Sint,
        AttributeType::UnsignedInt => TexelKind::Uint,
        _ => TexelKind::Float,
    }
}

impl nx2_shader::Environment for Replaying<'_> {
    fn header(&self) -> &[u32; 32] {
        &self.body.header.raw
    }
    fn instruction(&mut self, offset: u32) -> Option<u128> {
        let body = self.body;
        self.recorded(body.instructions.get(&offset), || format!("instruction {offset:#x}"))
            .flatten()
    }
    fn constant(&mut self, bank: u32, offset: u32) -> Option<u32> {
        let body = self.body;
        let what = || format!("constant c[{bank}][{offset:#x}]");
        self.recorded(body.constants.get(&(bank, offset)), what).flatten()
    }
    fn texture(&mut self, handle: u32) -> Option<(TextureKind, TexelKind)> {
        let body = self.body;
        self.recorded(body.textures.get(&handle), || format!("texture {handle:#x}")).flatten()
    }
    fn is_pointer(&mut self, bank: u32, offset: u32) -> bool {
        let body = self.body;
        let what = || format!("pointer c[{bank}][{offset:#x}]");
        self.recorded(body.pointers.get(&(bank, offset)), what).unwrap_or(false)
    }
    fn is_indirect_pointer(&mut self, bank: u32, offset: u32, indirect: u32) -> bool {
        let body = self.body;
        let what = || format!("indirect pointer c[{bank}][{offset:#x}]+{indirect:#x}");
        self.recorded(body.indirect_pointers.get(&(bank, offset, indirect)), what).unwrap_or(false)
    }
    fn is_null_pointer(&mut self, bank: u32, offset: u32) -> bool {
        let body = self.body;
        let what = || format!("null pointer c[{bank}][{offset:#x}]");
        self.recorded(body.null_pointers.get(&(bank, offset)), what).unwrap_or(false)
    }
    fn compute(&self) -> ComputeSizes {
        self.body.compute
    }
    fn mesh(&self) -> [u32; 3] {
        self.body.mesh
    }
    fn primitive_header(&self) -> Option<[u32; 32]> {
        self.body.primitive_header
    }
    fn is_in_pixels(&mut self) -> bool {
        self.body.is_in_pixels
    }
    fn blit_constants(&mut self) -> Option<u8> {
        Some(FIRST_ROOT_TABLE)
    }
    fn is_of_primitive(&mut self, location: u32) -> bool {
        location < 32 && self.runtime_info.per_primitive_generics >> location & 1 != 0
    }
    fn is_written(&mut self, location: u32, component: u32) -> bool {
        let stores = &self.runtime_info.previous_stage_stores;
        location < 32 && stores.generic_component(location as usize, component as usize)
    }
    fn attribute(&mut self, location: u32) -> TexelKind {
        if !matches!(self.stage, Stage::VertexA | Stage::VertexB) {
            return TexelKind::Float;
        }
        let types = &self.runtime_info.generic_input_types;
        types.get(location as usize).map_or(TexelKind::Float, |kind| texel_kind(*kind))
    }
    fn has_attribute(&mut self, location: u32) -> bool {
        let types = &self.runtime_info.generic_input_types;
        types.get(location as usize).is_none_or(|kind| *kind != AttributeType::Disabled)
    }
    fn tests_early(&self) -> bool {
        self.runtime_info.force_early_z
    }
    fn times_w(&self) -> u32 {
        self.runtime_info.noperspective_outputs
    }
    fn undoes_w(&self) -> bool {
        self.runtime_info.scaled_noperspective_inputs
    }
    fn alpha_test(&self) -> Option<AlphaTest> {
        let how = match self.runtime_info.alpha_test_func? {
            CompareFunction::Never => Comparison::Never,
            CompareFunction::Less => Comparison::Less,
            CompareFunction::Equal => Comparison::Equal,
            CompareFunction::LessThanEqual => Comparison::LessEqual,
            CompareFunction::Greater => Comparison::Greater,
            CompareFunction::NotEqual => Comparison::NotEqual,
            CompareFunction::GreaterThanEqual => Comparison::GreaterEqual,
            CompareFunction::Always => return None,
        };
        Some(AlphaTest { how, with: self.runtime_info.alpha_test_reference.to_bits() })
    }
    fn has_two_sources(&self) -> bool {
        self.runtime_info.dual_source_blend
    }
    fn point_size(&self) -> Option<u32> {
        self.runtime_info.fixed_state_point_size.map(f32::to_bits)
    }
    fn is_y_negated(&self) -> bool {
        self.runtime_info.y_negate
    }
    fn target(&mut self, index: u32) -> TexelKind {
        let types = &self.runtime_info.color_output_types;
        types.get(index as usize).map_or(TexelKind::Float, |kind| texel_kind(*kind))
    }
    fn converts_depth(&self) -> bool {
        self.runtime_info.convert_depth_mode
    }
    fn quantizes_frag_depth_d24(&self) -> bool {
        self.runtime_info.quantize_frag_depth_d24
    }
}

/// `Settings::values.resolution_info`, and the first bits of a stage's textures and images
fn rescaling(first_texture: u32, first_image: u32) -> Option<Rescaling> {
    let ResolutionScalingInfo { up_scale, down_shift, active, .. } =
        settings::values.resolution_info;
    active.then_some(Rescaling { up_scale, down_shift, first_texture, first_image })
}

fn host_profile(profile: &Profile, support_float16: bool, bindings: &Bindings) -> HostProfile {
    HostProfile {
        float16: support_float16,
        int8: profile.support_int8,
        int64_atomics: profile.support_int64_atomics,
        subgroup32: profile.max_subgroup_size >= 32,
        nonuniform_indexing: profile.support_sampled_image_array_nonuniform_indexing,
        blurred_edges: profile.need_gather_subpixel_offset,
        formatless_reads: profile.support_typeless_image_loads,
        denormals_kept: profile.support_fp32_denorm_preserve,
        denormals_flushed: profile.support_fp32_denorm_flush
            && !profile.has_broken_fp32_denorm_flush,
        special_floats_kept: profile.support_fp32_signed_zero_nan_preserve,
        exact_floats: false,
        storage_alignment: profile.min_ssbo_alignment.max(1) as u32,
        meshes_by_address: false,
        bindless_bda: profile.bindless_bda,
        bindless_first_row: bindings.unified,
        cooperative_matrix: profile.support_cooperative_hmma.then_some([16, 8, 16]),
        rescaling: rescaling(bindings.texture_scaling_index, bindings.image_scaling_index),
        push_constants_at: 0,
        demote_to_helper: profile.support_demote_to_helper_invocation,
        vertex_instance_id: profile.support_vertex_instance_id,
        native_ndc: profile.support_native_ndc,
        warp_size_potentially_larger_than_guest: profile.warp_size_potentially_larger_than_guest,
    }
}

fn convert_error(error: nx2_shader::Error) -> ShaderError {
    ShaderError::NotImplemented(error.to_string())
}

// The lines of a 32-element group in a mesh program's stage buffer: one per attribute an output
// map enables, in attribute order (system values, then generics).
fn add_mesh_lines(sph: &ProgramHeader, lines: &mut Vec<u32>) -> ShaderResult<()> {
    if omap_systemc(sph) & 0xf7ff != 0 {
        return Err(ShaderError::NotImplemented(
            "Mesh outputs past the generic attributes".to_owned(),
        ));
    }
    for bit in 0..8 {
        if omap_systemb(sph) >> bit & 1 != 0 {
            lines.push(Attribute::PrimitiveId.0 as u32 + bit);
        }
    }
    for generic in 0..32 {
        for element in 0..4 {
            if output_generic(sph, generic) >> element & 1 != 0 {
                lines.push(Attribute::Generic0X.0 as u32 + generic as u32 * 4 + element);
            }
        }
    }
    Ok(())
}

// The maps of program_header.h, by their first byte
fn imap_systemb(sph: &ProgramHeader) -> u8 {
    sph.byte(23)
}
fn imap_systemc(sph: &ProgramHeader) -> u16 {
    u16::from_le_bytes([sph.byte(42), sph.byte(43)])
}
fn omap_systemb(sph: &ProgramHeader) -> u8 {
    sph.byte(53)
}
fn output_generic(sph: &ProgramHeader, index: usize) -> u8 {
    sph.byte(54 + index / 2) >> (index % 2 * 4) & 0xf
}
fn omap_systemc(sph: &ProgramHeader) -> u16 {
    u16::from_le_bytes([sph.byte(72), sph.byte(73)])
}

fn collect_interpolation_info(sph: &ProgramHeader, info: &mut Info) -> ShaderResult<()> {
    for index in 0..32 {
        let vector = sph.byte(24 + index);
        let mut imap = None;
        for component in 0..4 {
            let value = vector >> (component * 2) & 3;
            if value == 0 {
                continue;
            }
            if imap.is_some_and(|imap| imap != value) {
                return Err(ShaderError::NotImplemented("Per component interpolation".to_owned()));
            }
            imap = Some(value);
        }
        info.interpolation[index] = match imap {
            Some(1) => Interpolation::Flat,
            Some(3) => Interpolation::NoPerspective,
            _ => Interpolation::Smooth,
        };
    }
    Ok(())
}

/// The system values that the header lists, as nx2-shader names only the generics
fn gather_info_from_header(sph: &ProgramHeader, stage: Stage, info: &mut Info) {
    if stage == Stage::Fragment {
        for bit in 0..8 {
            let used = imap_systemb(sph) >> bit & 1 != 0;
            info.loads.set(Attribute::PrimitiveId.plus(bit), used);
        }
        info.stores_frag_depth = sph.omap_depth();
        info.stores_sample_mask = sph.omap_sample_mask();
        return;
    }
    let systemc = [
        (8, Attribute::PointSpriteS),
        (9, Attribute::PointSpriteT),
        (10, Attribute::FogCoordinate),
        (12, Attribute::TessellationEvaluationPointU),
        (13, Attribute::TessellationEvaluationPointV),
        (14, Attribute::InstanceId),
        (15, Attribute::VertexId),
    ];
    for bit in 0..8 {
        let attribute = Attribute::PrimitiveId.plus(bit);
        info.loads.set(attribute, imap_systemb(sph) >> bit & 1 != 0);
        info.stores.set(attribute, omap_systemb(sph) >> bit & 1 != 0);
        let distance = Attribute::ClipDistance0.plus(bit);
        info.loads.set(distance, imap_systemc(sph) >> bit & 1 != 0);
        let used = omap_systemc(sph) >> bit & 1 != 0;
        info.stores.set(distance, used);
        if used {
            info.used_clip_distances = bit as u32 + 1;
        }
    }
    for (bit, attribute) in systemc {
        info.loads.set(attribute, imap_systemc(sph) >> bit & 1 != 0);
        info.stores.set(attribute, omap_systemc(sph) >> bit & 1 != 0);
    }
}

/// Lichii's descriptors from the resources of a translation, in canonical sorted order per kind
/// (matching `nx2_shader::Prepared::summary` and `patch_bindless_rows` regardless of instruction
/// encounter order). The second value has, for each resource in `resources`, its place in Lichii's
/// order: the kind's list and the index there.
fn collect_descriptors(
    resources: &[Resource],
    indirect_offsets: &[u32],
    resource_handle_programs: &[u32],
    handle_programs: &[Vec<u32>],
    body: &Body,
    info: &mut Info,
) -> ShaderResult<Vec<(DescriptorKind, usize)>> {
    const DESCRIPTOR_SIZE_SHIFT: u32 = 3;
    let texels = |bank: u32, offset: u32| {
        let handle = body.constants.get(&(bank, offset)).copied().flatten();
        let texture = handle.and_then(|handle| body.textures.get(&handle).copied().flatten());
        texture.is_some_and(|(_, texels)| texels != TexelKind::Float)
    };
    info.handle_programs = handle_programs.to_vec();
    let mut banks: Vec<(u32, u32)> = Vec::new();
    let mut ssbos: Vec<(u32, u32, u32, bool)> = Vec::new();
    let mut tex_bufs: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut textures: Vec<(u32, u32, u32, TextureKind, bool, bool, u32)> = Vec::new();
    let mut img_bufs: Vec<(u32, u32, u32, u32, bool)> = Vec::new();
    let mut images: Vec<(u32, u32, u32, TextureKind, u32, bool)> = Vec::new();
    for (idx, &resource) in resources.iter().enumerate() {
        let ind = indirect_offsets.get(idx).copied().unwrap_or(u32::MAX);
        let hp = resource_handle_programs.get(idx).copied().unwrap_or(u32::MAX);
        match resource {
            Resource::ConstantBuffer { bank, size } => banks.push((bank, size)),
            Resource::StorageBuffer { bank, offset, written } => {
                ssbos.push((bank, offset, ind, written))
            }
            Resource::Texture { bank, offset, count, kind: TextureKind::Buffer, .. } => {
                tex_bufs.push((bank, offset, hp, count))
            }
            Resource::Texture { bank, offset, count, kind, depth, ms } => {
                textures.push((bank, offset, hp, kind, depth, ms, count))
            }
            Resource::Image { bank, offset, count, kind: TextureKind::Buffer, written } => {
                img_bufs.push((bank, offset, hp, count, written))
            }
            Resource::Image { bank, offset, count, kind, written } => {
                images.push((bank, offset, hp, kind, count, written))
            }
        }
    }
    banks.sort_unstable();
    ssbos.sort_unstable_by_key(|&(bank, offset, ind, _)| (bank, offset, ind != u32::MAX, ind));
    tex_bufs.sort_unstable_by_key(|&(bank, offset, hp, _)| (bank, offset, hp != u32::MAX, hp));
    textures.sort_unstable_by_key(|&(bank, offset, hp, kind, depth, ms, _)| {
        (bank, offset, hp != u32::MAX, hp, kind, depth, ms)
    });
    img_bufs.sort_unstable_by_key(|&(bank, offset, hp, _, _)| (bank, offset, hp != u32::MAX, hp));
    images.sort_unstable_by_key(|&(bank, offset, hp, kind, _, _)| {
        (bank, offset, hp != u32::MAX, hp, kind)
    });

    for &(bank, size) in &banks {
        if bank as usize >= Info::MAX_CBUFS {
            return Err(ShaderError::NotImplemented(format!("Constant buffer {bank}")));
        }
        info.constant_buffer_mask |= 1 << bank;
        info.constant_buffer_used_sizes[bank as usize] = size.next_multiple_of(16).min(0x1_0000);
        info.constant_buffer_descriptors.push(ConstantBufferDescriptor { index: bank, count: 1 });
    }
    if ssbos.len() > Info::MAX_SSBOS {
        return Err(ShaderError::NotImplemented(format!(
            "Storage buffer count exceeds MAX_SSBOS ({})",
            Info::MAX_SSBOS
        )));
    }
    for &(bank, offset, indirect_offset, written) in &ssbos {
        info.storage_buffers_descriptors.push(StorageBufferDescriptor {
            cbuf_index: bank,
            cbuf_offset: offset,
            indirect_offset,
            count: 1,
            is_written: written,
            ..StorageBufferDescriptor::default()
        });
    }
    for &(bank, offset, hp, count) in &tex_bufs {
        info.texture_buffer_descriptors.push(TextureBufferDescriptor {
            cbuf_index: bank,
            cbuf_offset: offset,
            handle_program: hp,
            count,
            size_shift: DESCRIPTOR_SIZE_SHIFT,
            ..TextureBufferDescriptor::default()
        });
    }
    for &(bank, offset, hp, kind, depth, ms, count) in &textures {
        info.texture_descriptors.push(TextureDescriptor {
            type_: texture_type(kind),
            is_depth: depth,
            is_multisample: ms,
            is_integer: !depth && hp == u32::MAX && texels(bank, offset),
            cbuf_index: bank,
            cbuf_offset: offset,
            handle_program: hp,
            count,
            size_shift: DESCRIPTOR_SIZE_SHIFT,
            is_descriptor_array: count > 1,
            ..TextureDescriptor::default()
        });
    }
    for &(bank, offset, hp, count, written) in &img_bufs {
        info.image_buffer_descriptors.push(ImageBufferDescriptor {
            is_written: written,
            is_read: true,
            is_integer: hp != u32::MAX || texels(bank, offset),
            cbuf_index: bank,
            cbuf_offset: offset,
            handle_program: hp,
            count,
            size_shift: DESCRIPTOR_SIZE_SHIFT,
            ..ImageBufferDescriptor::default()
        });
    }
    for &(bank, offset, hp, kind, count, written) in &images {
        info.image_descriptors.push(ImageDescriptor {
            type_: texture_type(kind),
            is_written: written,
            is_read: true,
            is_integer: hp != u32::MAX || texels(bank, offset),
            cbuf_index: bank,
            cbuf_offset: offset,
            handle_program: hp,
            count,
            size_shift: DESCRIPTOR_SIZE_SHIFT,
            ..ImageDescriptor::default()
        });
    }

    let mut places = Vec::with_capacity(resources.len());
    for (idx, &resource) in resources.iter().enumerate() {
        let ind = indirect_offsets.get(idx).copied().unwrap_or(u32::MAX);
        let hp = resource_handle_programs.get(idx).copied().unwrap_or(u32::MAX);
        places.push(match resource {
            Resource::ConstantBuffer { bank, .. } => {
                let index = banks.iter().position(|&(other, _)| other == bank);
                (DescriptorKind::ConstantBuffer, index.expect("a bank of the list"))
            }
            Resource::StorageBuffer { bank, offset, .. } => {
                let index = ssbos.iter().position(|&(b, o, i, _)| (b, o, i) == (bank, offset, ind));
                (DescriptorKind::StorageBuffer, index.expect("an ssbo of the list"))
            }
            Resource::Texture { bank, offset, kind: TextureKind::Buffer, .. } => {
                let index =
                    tex_bufs.iter().position(|&(b, o, h, _)| (b, o, h) == (bank, offset, hp));
                (DescriptorKind::TextureBuffer, index.expect("a texel buffer of the list"))
            }
            Resource::Texture { bank, offset, kind, depth, ms, .. } => {
                let index = textures.iter().position(|&(b, o, h, k, d, m, _)| {
                    (b, o, h, k, d, m) == (bank, offset, hp, kind, depth, ms)
                });
                (DescriptorKind::Texture, index.expect("a texture of the list"))
            }
            Resource::Image { bank, offset, kind: TextureKind::Buffer, .. } => {
                let index =
                    img_bufs.iter().position(|&(b, o, h, _, _)| (b, o, h) == (bank, offset, hp));
                (DescriptorKind::ImageBuffer, index.expect("an image buffer of the list"))
            }
            Resource::Image { bank, offset, kind, .. } => {
                let index = images
                    .iter()
                    .position(|&(b, o, h, k, _, _)| (b, o, h, k) == (bank, offset, hp, kind));
                (DescriptorKind::Image, index.expect("an image of the list"))
            }
        });
    }
    Ok(places)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DescriptorKind {
    ConstantBuffer,
    StorageBuffer,
    TextureBuffer,
    ImageBuffer,
    Texture,
    Image,
}

/// `TranslateProgram`. Its environment is read as in Lichii: a read it has no answer for is the
/// error, whatever nx2-shader makes of it.
///
/// Lichii leaves an access through a pointer that is null now without a buffer, and it reads as zero.
/// nx2-shader refuses it, so the translation is then done again with a storage buffer in the place
/// of the pointer: the buffer cache binds its null buffer. The slot stays in
/// `null_storage_pointer_slots`, and the pipeline is built again once it holds a pointer.
pub fn translate_program(
    env: &mut dyn Environment,
    host_info: &HostTranslateInfo,
) -> ShaderResult<Program> {
    let stage = env.shader_stage();
    let sph = *env.sph();
    let mut program =
        Program { stage, local_memory_size: env.local_memory_size(), ..Program::default() };
    match stage {
        Stage::TessellationControl => {
            program.invocations = sph.threads_per_input_primitive();
        }
        Stage::Geometry => {
            program.output_topology = sph.output_topology();
            program.output_vertices = sph.max_output_vertices();
            program.invocations = sph.threads_per_input_primitive();
            program.is_geometry_passthrough = sph.geometry_passthrough();
            if program.is_geometry_passthrough {
                let mask = *env.gp_passthrough_mask();
                for index in 0..mask.len() as u64 * 32 {
                    // Only position and the generics can pass through: the skip mask covers every
                    // attribute word, and a cleared register would otherwise declare vertex and
                    // instance ids, front face, point coords and tess coords as geometry inputs.
                    let attribute = Attribute(index);
                    let allowed = (attribute >= Attribute::PositionX
                        && attribute <= Attribute::PositionW)
                        || attribute.is_generic();
                    let skipped = mask[index as usize / 32] >> (index % 32) & 1 != 0;
                    program.info.passthrough.set(attribute, allowed && !skipped);
                }
            }
        }
        Stage::Compute => {
            program.workgroup_size = env.workgroup_size();
            program.shared_memory_size = env.shared_memory_size();
        }
        Stage::Task | Stage::Mesh => {
            // SET_MESH_SHADER_A: topology 3:0, max vertex 12:4, max primitive 22:13;
            // SET_MESH_SHADER_B: mesh threads 25:20; SET_MESH_INIT_SHADER: task threads 5:0, local
            // buffer lines 20:12, lines passed to the mesh stage 30:22 (lines are 128 bytes).
            let [shader_a, shader_b, init] = *env.mesh_registers();
            let lines = (init >> 12 & 0x1ff).max(init >> 22 & 0x1ff);
            program.mesh.payload_words = lines.max(1) * 32;
            program.mesh.topology = shader_a & 0xf;
            program.mesh.max_vertices = shader_a >> 4 & 0x1ff;
            program.mesh.max_primitives = shader_a >> 13 & 0x3ff;
            let threads = if stage == Stage::Task { init & 0x3f } else { shader_b >> 20 & 0x3f };
            program.workgroup_size = [threads.max(1), 1, 1];
            if stage == Stage::Mesh {
                if !matches!(program.mesh.topology, 0 | 1 | 4) {
                    return Err(ShaderError::NotImplemented(format!(
                        "Mesh output topology {} (SET_MESH_SHADER_A {shader_a:#010x})",
                        program.mesh.topology
                    )));
                }
                add_mesh_lines(&sph, &mut program.mesh.vertex_lines)?;
                add_mesh_lines(env.mesh_primitive_header(), &mut program.mesh.primitive_lines)?;
            }
        }
        Stage::VertexA | Stage::VertexB | Stage::TessellationEval | Stage::Fragment => {}
    }
    if stage == Stage::Compute && env.local_memory_high_size()? != 0 {
        static WARNINGS: AtomicU32 = AtomicU32::new(0);
        if WARNINGS.fetch_add(1, Ordering::Relaxed) < 8 {
            log_warning!("nx2-shader has no local memory at the top of its address space");
        }
    }

    let (
        DetailedTranslation {
            translation,
            resource_indirect_offsets,
            resource_handle_programs,
            handle_programs,
        },
        body,
    ) = run(env, host_info)?;
    let is_in_pixels = body.is_in_pixels;
    let info = &mut program.info;
    info.nvn_buffer_base = match stage {
        Stage::VertexA | Stage::VertexB | Stage::Task => 0x110,
        Stage::TessellationControl => 0x210,
        Stage::TessellationEval | Stage::Mesh | Stage::Compute => 0x310,
        Stage::Geometry => 0x410,
        Stage::Fragment => 0x510,
    };
    info.is_task = stage == Stage::Task;
    info.is_mesh = stage == Stage::Mesh;
    if matches!(stage, Stage::Task | Stage::Mesh) {
        info.uses_workgroup_id = true;
        info.uses_local_invocation_id = true;
    }
    // The pipelines ask the driver for subgroups of 32 when a program votes.
    info.uses_subgroup_vote = translation.needs_subgroup32;
    info.uses_rescaling_uniform = translation.reads_rescaling;
    info.uses_render_area = translation.reads_render_area || is_in_pixels;
    info.requires_coherent_global_memory = translation.coherent_global;
    info.requires_coherent_image_memory = translation.coherent_image;
    info.uses_cooperative_matrix = translation.uses_cooperative_matrix;
    if stage != Stage::Compute {
        gather_info_from_header(&sph, stage, info);
    }
    for component in 0..128 {
        let attribute = Attribute::Generic0X.plus(component);
        info.loads.set(attribute, translation.inputs >> component & 1 != 0);
        if stage != Stage::Fragment {
            info.stores.set(attribute, translation.outputs >> component & 1 != 0);
        }
    }
    if stage == Stage::Fragment {
        for target in 0..8 {
            let components = (translation.outputs >> (target * 4)) as u8 & 0xf;
            info.frag_color_components[target] = components;
            info.stores_frag_color[target] = components != 0;
        }
        info.loads.set(Attribute::PointSpriteS, translation.reads_point);
        info.loads.set(Attribute::PointSpriteT, translation.reads_point);
        collect_interpolation_info(&sph, info)?;
    }
    if stage == Stage::Mesh {
        // Its outputs come from the stage buffer lines, not attribute stores; the next stage
        // reads what they name.
        for line in program.mesh.vertex_lines.iter().chain(&program.mesh.primitive_lines) {
            info.stores.set(Attribute(u64::from(*line)), true);
        }
    }
    collect_descriptors(
        &translation.resources,
        &resource_indirect_offsets,
        &resource_handle_programs,
        &handle_programs,
        &body,
        info,
    )?;
    limit_sampled_texture_arrays(info, host_info)?;
    program.body = Some(Arc::new(body));
    Ok(program)
}

fn run(
    env: &mut dyn Environment,
    host_info: &HostTranslateInfo,
) -> ShaderResult<(DetailedTranslation, Body)> {
    let stage = env.shader_stage();
    let primitive_header = env.mesh_primitive_header().raw;
    let is_in_pixels = stage == Stage::VertexB && env.read_viewport_transform_state() == 0;
    let body = Body {
        header: *env.sph(),
        compute: ComputeSizes {
            workgroup: env.workgroup_size(),
            shared: env.shared_memory_size(),
            local: env.local_memory_size(),
        },
        mesh: *env.mesh_registers(),
        primitive_header: (primitive_header != [0; 32]).then_some(primitive_header),
        support_float16: host_info.support_float16,
        is_in_pixels,
        ..Body::default()
    };
    // What a program uses does not depend on these; emit_spirv has the pipeline's own profile.
    let host = HostProfile {
        float16: host_info.support_float16,
        subgroup32: true,
        nonuniform_indexing: true,
        formatless_reads: !host_info.needs_typeless_read_formats,
        storage_alignment: host_info.min_ssbo_alignment.max(1) as u32,
        rescaling: rescaling(0, 0),
        ..HostProfile::default()
    };
    let mut recording = Recording { env, body, error: None };
    let prepared = nx2_shader::prepare(nx2_stage(stage), &mut recording, &host);
    if let Some(error) = recording.error {
        return Err(error);
    }
    let prepared = prepared.map_err(convert_error)?;
    let summary = prepared.summary_detailed(&mut recording, &host);
    if let Some(error) = recording.error {
        return Err(error);
    }
    let summary = summary.map_err(convert_error)?;
    recording.body.prepared = Some(prepared);
    Ok((summary, recording.body))
}

/// `Optimization::LimitSampledTextureArrays`. nx2-shader's arrays have one size, so where Lichii
/// would cut them the program is refused.
fn limit_sampled_texture_arrays(info: &Info, host_info: &HostTranslateInfo) -> ShaderResult<()> {
    if !info.texture_descriptors.iter().any(|desc| desc.is_descriptor_array) {
        return Ok(());
    }
    let mut host_info = host_info.clone();
    host_info.apply_descriptor_limit_policy();
    let buffers_and_images = num_descriptors(&info.constant_buffer_descriptors)
        + num_descriptors(&info.storage_buffers_descriptors)
        + num_descriptors(&info.image_descriptors)
        + num_descriptors(&info.image_buffer_descriptors);
    // Textures are combined image samplers, counted as samplers too; texel buffers are not.
    let samplers = num_descriptors(&info.texture_descriptors);
    let sampled = samplers + num_descriptors(&info.texture_buffer_descriptors);
    if sampled <= host_info.max_per_stage_descriptor_sampled_images
        && sampled <= host_info.max_descriptor_set_sampled_images
        && samplers <= host_info.max_per_stage_descriptor_samplers
        && samplers <= host_info.max_descriptor_set_samplers
        && sampled + buffers_and_images <= host_info.max_per_stage_resources
    {
        return Ok(());
    }
    Err(ShaderError::NotImplemented(format!(
        "Texture arrays exceed descriptor limits: samplers={samplers}, sampled={sampled}, \
         resources={}",
        sampled + buffers_and_images
    )))
}

/// `Optimization::LimitPipelineSampledTextureArrays`
pub fn limit_pipeline_sampled_texture_arrays(
    programs: &[&Program],
    host_info: &HostTranslateInfo,
) -> ShaderResult<()> {
    let (mut arrays, mut samplers, mut sampled_images) = (0, 0, 0);
    for program in programs {
        let textures = &program.info.texture_descriptors;
        arrays += textures.iter().filter(|desc| desc.is_descriptor_array).count();
        samplers += num_descriptors(textures);
        sampled_images += num_descriptors(&program.info.texture_buffer_descriptors);
    }
    sampled_images += samplers;
    if arrays == 0
        || (samplers <= host_info.max_descriptor_set_samplers
            && sampled_images <= host_info.max_descriptor_set_sampled_images)
    {
        return Ok(());
    }
    Err(ShaderError::NotImplemented(format!(
        "Texture arrays exceed the pipeline's descriptor limits: samplers={samplers}, \
         sampled={sampled_images}"
    )))
}

/// `Optimization::LimitSharedStageSampledTextureArrays`: programs that share one shader stage, with
/// `auxiliary_resources` beside theirs
pub fn limit_shared_stage_sampled_texture_arrays(
    programs: &[&Program],
    host_info: &HostTranslateInfo,
    auxiliary_resources: u32,
) -> ShaderResult<()> {
    let mut other_resources = auxiliary_resources;
    for program in programs {
        let info = &program.info;
        other_resources += num_descriptors(&info.constant_buffer_descriptors)
            + num_descriptors(&info.storage_buffers_descriptors)
            + num_descriptors(&info.image_buffer_descriptors)
            + num_descriptors(&info.image_descriptors);
    }
    // The pipeline limiter already counts every texture array and texel buffer across programs.
    // Give it the budget of their shared host stage, after the non-sampled resources.
    let mut shared = host_info.clone();
    shared.max_descriptor_set_samplers =
        host_info.max_descriptor_set_samplers.min(host_info.max_per_stage_descriptor_samplers);
    shared.max_descriptor_set_sampled_images = host_info
        .max_descriptor_set_sampled_images
        .min(host_info.max_per_stage_descriptor_sampled_images)
        .min(host_info.max_per_stage_resources.saturating_sub(other_resources));
    limit_pipeline_sampled_texture_arrays(programs, &shared)
}

/// `Optimization::HasBrokenPattern`: a fragment program that shuffles its position between the
/// invocations of a subgroup. nx2-shader does not say what a shuffle's operand is, so a program
/// that may be one is named in the log and kept.
#[must_use]
pub fn has_broken_pattern(program: &Program) -> bool {
    let shuffles = |bits: &u128| isa::decode(*bits).is_ok_and(|inst| inst.op() == isa::Op::Shfl);
    if program.stage == Stage::Fragment
        && let Some(body) = &program.body
        && body.instructions.values().flatten().any(shuffles)
    {
        static WARNINGS: AtomicU32 = AtomicU32::new(0);
        if WARNINGS.fetch_add(1, Ordering::Relaxed) < 8 {
            log_warning!(
                "A fragment program shuffles between invocations; whether it shuffles its position, \
                 which some drivers build wrong, is not known"
            );
        }
    }
    false
}

/// `Maxwell::Flow::CFG::HasLocalMemoryAccesses`, over all instructions of the program instead of
/// those that its control flow reaches
#[must_use]
pub fn has_local_memory_accesses(env: &dyn Environment) -> bool {
    let header = if env.shader_stage() == Stage::Compute { 0 } else { NATIVE_HEADER_SIZE };
    let start = (env.start_address() + header) as usize / size_of::<u64>();
    let code = env.code().get(start..).unwrap_or_default();
    code.chunks_exact(2).any(|words| {
        let bits = u128::from(words[1]) << 64 | u128::from(words[0]);
        isa::decode(bits).is_ok_and(|inst| matches!(inst.op(), isa::Op::Ldl | isa::Op::Stl))
    })
}

/// `Maxwell::TrimGeometryPassthrough`: only for a geometry program that passes its inputs through,
/// which nx2-shader refuses
pub fn trim_geometry_passthrough(_program: &Program) -> ShaderResult<()> {
    Err(ShaderError::NotImplemented("Emulated geometry passthrough".to_owned()))
}

/// `Optimization::SharedMemoryBoundsPass`
pub fn shared_memory_bounds_pass(program: &Program, max_shared_memory: u32) -> ShaderResult<()> {
    Err(ShaderError::NotImplemented(format!(
        "nx2-shader can't bound {} bytes of shared memory to the device's {max_shared_memory}",
        program.shared_memory_size
    )))
}

/// `Backend::SPIRV::EmitMeshEmulationVertex`: the vertex shader that reads what a mesh program
/// wrote as compute
pub fn emit_mesh_emulation_vertex(_mesh: &MeshInfo) -> ShaderResult<Vec<u32>> {
    Err(ShaderError::NotImplemented(
        "nx2-shader makes no compute shader of a mesh program, and no vertex shader for its output"
            .to_owned(),
    ))
}

/// `Backend::SPIRV::EmitMeshEmulationDistribution`: the compute shader that gives a task program's
/// workgroups their place in the output
pub fn emit_mesh_emulation_distribution(_profile: &Profile) -> ShaderResult<Vec<u32>> {
    Err(ShaderError::NotImplemented(
        "nx2-shader makes no compute shader of a task program, and none that distributes its work"
            .to_owned(),
    ))
}

/// `MergeDualVertexPrograms`: a program in the VertexA slot is Switch 1's.
pub fn merge_dual_vertex_programs(
    _vertex_a: &Program,
    _vertex_b: &Program,
    _host_info: &HostTranslateInfo,
) -> ShaderResult<Program> {
    Err(ShaderError::NotImplemented("Dual vertex programs".to_owned()))
}

/// `GenerateGeometryPassthrough`: a geometry program that writes the layer for hosts whose vertex
/// stage can't
pub fn generate_geometry_passthrough(
    _host_info: &HostTranslateInfo,
    _source_program: &Program,
    _output_topology: OutputTopology,
) -> ShaderResult<Program> {
    Err(ShaderError::NotImplemented(
        "nx2-shader makes no geometry program for a host without a layer output in the vertex stage"
            .to_owned(),
    ))
}

/// `ConvertLegacyToGeneric`. nx2-shader refuses the attributes of fixed function varyings, so a
/// program that has them does not come here; a header can still list them.
pub fn convert_legacy_to_generic(program: &Program, _runtime_info: &RuntimeInfo) {
    if program.info.stores.legacy() || program.info.loads.legacy() {
        static WARNINGS: AtomicU32 = AtomicU32::new(0);
        if WARNINGS.fetch_add(1, Ordering::Relaxed) < 8 {
            log_warning!("nx2-shader has no fixed function varyings");
        }
    }
}

/// What a pipeline's runtime info asks of a program and nx2-shader can't do
#[must_use]
pub fn unsupported_runtime_info(
    _profile: &Profile,
    runtime_info: &RuntimeInfo,
    _program: &Program,
) -> Vec<&'static str> {
    let scaled = |kind: &AttributeType| {
        matches!(kind, AttributeType::SignedScaled | AttributeType::UnsignedScaled)
    };
    [
        (runtime_info.xfb_count != 0, "transform feedback"),
        (runtime_info.mesh_as_compute, "mesh programs as compute"),
        (runtime_info.generic_input_types.iter().any(scaled), "scaled integer attributes"),
    ]
    .into_iter()
    .filter_map(|(needed, what)| needed.then_some(what))
    .collect()
}

fn warn_unsupported_runtime_info(profile: &Profile, runtime_info: &RuntimeInfo, program: &Program) {
    static LOGGED: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    for what in unsupported_runtime_info(profile, runtime_info, program) {
        let mut logged = LOGGED.lock().expect("a list of names");
        if !logged.contains(&what) {
            logged.push(what);
            log_warning!("A pipeline needs {what}, which nx2-shader does not have");
        }
    }
}

/// Whether emitting `program` with `profile` will use native `SPV_KHR_cooperative_matrix`
/// (requiring `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`).
#[must_use]
pub fn uses_cooperative_matrix(profile: &Profile, program: &Program) -> bool {
    profile.support_cooperative_hmma
        && program
            .body
            .as_deref()
            .and_then(|body| body.prepared.as_ref())
            .is_some_and(Prepared::can_use_cooperative_matrix)
}

/// `EmitSPIRV`
pub fn emit_spirv(
    profile: &Profile,
    runtime_info: &RuntimeInfo,
    program: &Program,
    bindings: &mut Bindings,
) -> ShaderResult<Vec<u32>> {
    let body = program.body.as_deref();
    let body = body.ok_or_else(|| ShaderError::Logic("Emitting a program's summary".to_owned()))?;
    warn_unsupported_runtime_info(profile, runtime_info, program);
    let mut replaying = Replaying { body, runtime_info, stage: program.stage, missing: None };
    let host = host_profile(profile, body.support_float16, bindings);
    let result = if let Some(prepared) = &body.prepared {
        prepared.emit_detailed(0, &mut replaying, &host)
    } else {
        nx2_shader::translate(nx2_stage(program.stage), 0, &mut replaying, &host).map(
            |translation| DetailedTranslation {
                resource_indirect_offsets: vec![u32::MAX; translation.resources.len()],
                resource_handle_programs: vec![u32::MAX; translation.resources.len()],
                handle_programs: Vec::new(),
                translation,
            },
        )
    };
    if let Some(what) = replaying.missing {
        return Err(ShaderError::Logic(format!("Emitting reads what translating did not: {what}")));
    }
    let DetailedTranslation {
        translation: Translation { mut spirv, resources, .. },
        resource_indirect_offsets,
        resource_handle_programs,
        handle_programs,
    } = result.map_err(convert_error)?;
    let mut info = Info::default();
    let places = collect_descriptors(
        &resources,
        &resource_indirect_offsets,
        &resource_handle_programs,
        &handle_programs,
        body,
        &mut info,
    )?;
    let numbers = number_bindings(profile, program.stage, &info, &places, bindings);
    if !profile.bindless_bda {
        patch_bindings(&mut spirv, &numbers);
    }
    Ok(spirv)
}

/// The set and binding of each resource, as the `Define` functions of `spirv_emit_context.cpp` count
/// them: constant buffers, storage buffers, texture buffers, image buffers, textures and images.
/// Large texture arrays of graphics stages count in set 1.
fn number_bindings(
    profile: &Profile,
    stage: Stage,
    info: &Info,
    places: &[(DescriptorKind, usize)],
    bindings: &mut Bindings,
) -> Vec<(u32, u32)> {
    assert!(profile.unified_descriptor_binding, "Vulkan has one number for all bindings");
    let graphics_stage = !matches!(stage, Stage::Compute | Stage::Task | Stage::Mesh);
    let mut take = |count: usize| {
        let first = bindings.unified;
        bindings.unified += count as u32;
        (0..count as u32).map(|index| (0, first + index)).collect::<Vec<_>>()
    };
    let constant_buffers = take(info.constant_buffer_descriptors.len());
    let storage_buffers = take(info.storage_buffers_descriptors.len());
    let texture_buffers = take(info.texture_buffer_descriptors.len());
    let image_buffers = take(info.image_buffer_descriptors.len());
    let mut textures = Vec::new();
    for desc in &info.texture_descriptors {
        let separate = !profile.bindless_bda
            && profile.separate_texture_arrays
            && graphics_stage
            && is_separate_texture_array(desc);
        let (set, counter) =
            if separate { (1, &mut bindings.separate_texture) } else { (0, &mut bindings.unified) };
        textures.push((set, *counter));
        *counter += if profile.bindless_bda { desc.count } else { 1 };
        bindings.texture_scaling_index += 1;
    }
    let mut images = Vec::new();
    for desc in &info.image_descriptors {
        images.push((0, bindings.unified));
        bindings.unified += if profile.bindless_bda { desc.count } else { 1 };
        bindings.image_scaling_index += 1;
    }
    let number = |(kind, index): &(DescriptorKind, usize)| match kind {
        DescriptorKind::ConstantBuffer => constant_buffers[*index],
        DescriptorKind::StorageBuffer => storage_buffers[*index],
        DescriptorKind::TextureBuffer => texture_buffers[*index],
        DescriptorKind::ImageBuffer => image_buffers[*index],
        DescriptorKind::Texture => textures[*index],
        DescriptorKind::Image => images[*index],
    };
    places.iter().map(number).collect()
}

/// nx2-shader numbers its bindings from 0 in the order of its resources, in one set. Changes them
/// to these.
fn patch_bindings(spirv: &mut [u32], numbers: &[(u32, u32)]) {
    const OP_DECORATE: u32 = 71;
    const OP_FUNCTION: u32 = 54;
    const BINDING: u32 = 33;
    const DESCRIPTOR_SET: u32 = 34;
    const FIRST_INSTRUCTION: usize = 5;
    let mut set_words = BTreeMap::new();
    let mut variables = Vec::new();
    let mut at = FIRST_INSTRUCTION;
    while at < spirv.len() {
        let (code, length) = (spirv[at] & 0xffff, (spirv[at] >> 16) as usize);
        if code == OP_FUNCTION || length == 0 {
            break;
        }
        if code == OP_DECORATE && length == 4 {
            match spirv[at + 2] {
                DESCRIPTOR_SET => {
                    set_words.insert(spirv[at + 1], at + 3);
                }
                BINDING => variables.push((spirv[at + 1], at + 3)),
                _ => {}
            }
        }
        at += length;
    }
    for (variable, word) in variables {
        let (set, binding) = numbers[spirv[word] as usize];
        spirv[word] = binding;
        spirv[set_words[&variable]] = set;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader_environment::shader_info::{
        CbufBinding, evaluate_texture_handle_cached, storage_buffer_base,
    };
    use std::cell::RefCell;

    #[test]
    fn handle_program_evaluates_with_unaligned_ssbo_base() {
        // Synthetic fragment shader:
        //   ULDC.B64 UR8, c[0x2][0x10]
        //   LDG.A64.UR64.B32 R4, PT, RZ, UR8, 0x20, PT
        //   R2UR UR4, R4
        //   MOV R6, 0x3f000000, lanes=0xf
        //   MOV R7, 0x3f000000, lanes=0xf
        //   TEX.SCR.2D.LZ R0, R2, PT, R6, RZ, UR4, mask=0xf
        //   EXIT PT
        let asm = [
            "ULDC.B64 UR8, c[0x2][0x10]",
            "LDG.A64.UR64.B32 R4, PT, RZ, UR8, 0x20, PT",
            "R2UR UR4, PT, R4",
            "MOV R6, 0x3f000000, lanes=0xf",
            "MOV R7, 0x3f000000, lanes=0xf",
            "TEX.SCR.2D.LZ R0, R2, PT, R6, RZ, UR4, mask=0xf",
            "EXIT PT",
        ];
        let code: Vec<u128> =
            asm.iter().map(|line| nx2_shader::isa::assemble(line).unwrap().bits()).collect();

        struct Env {
            header: [u32; 32],
            code: Vec<u128>,
        }
        impl nx2_shader::Environment for Env {
            fn header(&self) -> &[u32; 32] {
                &self.header
            }
            fn instruction(&mut self, offset: u32) -> Option<u128> {
                self.code.get(offset as usize / 16).copied()
            }
            fn constant(&mut self, _: u32, _: u32) -> Option<u32> {
                Some(0)
            }
            fn texture(&mut self, _: u32) -> Option<(TextureKind, TexelKind)> {
                Some((TextureKind::D2, TexelKind::Float))
            }
            fn is_pointer(&mut self, bank: u32, offset: u32) -> bool {
                bank == 2 && offset == 0x10
            }
            fn compute(&self) -> ComputeSizes {
                ComputeSizes::default()
            }
            fn mesh(&self) -> [u32; 3] {
                [0; 3]
            }
        }

        let mut header = [0; 32];
        header[18] = 0xf;
        let mut env = Env { header, code };
        let host = HostProfile { storage_alignment: 16, ..HostProfile::default() };
        let prep = nx2_shader::prepare(nx2_shader::Stage::Fragment, &mut env, &host).unwrap();
        let detailed = prep.summary_detailed(&mut env, &host).unwrap();

        let body = Body::default();
        let mut info = Info::default();
        collect_descriptors(
            &detailed.translation.resources,
            &detailed.resource_indirect_offsets,
            &detailed.resource_handle_programs,
            &detailed.handle_programs,
            &body,
            &mut info,
        )
        .unwrap();

        assert_eq!(info.handle_programs.len(), 1);
        assert_eq!(info.texture_descriptors.len(), 1);
        assert_eq!(info.texture_descriptors[0].handle_program, 0);
        assert_eq!(info.storage_buffers_descriptors.len(), 1);

        // Unaligned 64-bit SSBO pointer 0x1000_0008 with storage_alignment = 16;
        // guest texture handle lives at 0x1000_0008 + 0x20 = 0x1000_0028.
        let ssbo_ptr: u64 = 0x0000_0001_0000_0008;
        let expected_handle: u32 = 0x0012_3456;
        let mut cbuf2 = [0u8; 64];
        cbuf2[0x10..0x18].copy_from_slice(&ssbo_ptr.to_le_bytes());

        let mut cbuf_address = |index: u32| -> CbufBinding<'_> {
            if index == 2 {
                CbufBinding { address: 0x2000, size: cbuf2.len() as u32, inline_data: Some(&cbuf2) }
            } else {
                CbufBinding::default()
            }
        };
        let mut read_u32_fn =
            |addr: u64| -> u32 { if addr == ssbo_ptr + 0x20 { expected_handle } else { 0 } };
        let mut read_u64_fn = |_addr: u64| -> u64 { 0 };
        let base0 = storage_buffer_base(&info, 0, &mut read_u64_fn, &mut cbuf_address, 16);
        assert_eq!(base0, 0x0000_0001_0000_0000);

        let read_u32_cell = RefCell::new(&mut read_u32_fn as &mut dyn FnMut(u64) -> u32);
        let mut storage_base = |binding: u32| if binding == 0 { base0 } else { 0 };
        let evaluated = evaluate_texture_handle_cached(
            &info,
            info.texture_descriptors[0].handle_program,
            &mut cbuf_address,
            &read_u32_cell,
            &mut storage_base,
            0,
        );
        assert_eq!(evaluated, expected_handle);
    }
}
