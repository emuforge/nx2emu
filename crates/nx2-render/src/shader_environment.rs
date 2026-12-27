//! `video_core/shader_environment` (.h and.cpp) (upstream reference), with `shader_recompiler/{environment.h, program_header.h}`.
//!
//! Every program is one of the console's own, so what only Maxwell code needs is not here: `TryFindSize`, `CalculateHash`,
//! instructions outside of the captured code, and `TranslateProgramAddress`, as nx2-shader finds indirect branches itself.
//!
//! C++ throws from the reads. Here they return [`ShaderError`]. An environment keeps pointers to the engine and to graphics
//! memory, as in C++, since its reads come from inside of a translation; `detach_from_live_state` takes them away before a
//! translation goes to another thread.
//!
//! The maps are ordered, as the bytes of a record must be the same for the same answers: records are compared by them.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

pub mod capture;
pub mod cityhash;
pub mod gpu_memory;
pub mod log;
pub mod pipeline_cache_files;
pub mod shader_info;
pub mod translate;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use nx2_gpu::engines::kepler_compute::{self, KeplerCompute};
use nx2_gpu::engines::maxwell_3d::regs::{self as maxwell, SamplerBinding, ShaderType};
use nx2_gpu::engines::maxwell_3d::{
    EngineHint, HLEReplacementAttributeType, Maxwell3D, RootTables,
};

use self::capture::{
    CaptureResult, INSTRUCTION_SIZE, Instruction, LoweredNativeCode, NativeLoweringInputs,
    ProgramCaptureState, code_bytes, has_native_address_map, instruction_from_bytes,
    lower_native_program, make_lowered_native_code, native_program_address, native_shader_hash,
    native_trap_offsets, verify_trap_guards,
};
use self::cityhash::city_hash64;
use self::gpu_memory::MemoryManager;
use self::log::{log_debug, log_error, log_info, log_warning};
use self::pipeline_cache_files::{
    FileLock, PIPELINE_CACHE_LOCK_WAIT, PIPELINE_CACHE_MAGIC, pipeline_cache_lock_path, with_suffix,
};
use self::shader_info::{
    Descriptor, Info, ReplaceConstant, Stage, TexturePixelFormat, TextureType,
};
use crate::cache_types::GPUVAddr;
use crate::shader_cache::shader_cache_v2;
use crate::shader_cache::shader_stage_translation::{
    can_flush_texture_pool, texture_pool_bytes, texture_pool_last_address,
};
use crate::surface::{PixelFormat, is_pixel_format_integer};
use crate::texture_cache::format_lookup_table::pixel_format_from_texture_info;
use crate::textures::texture::{
    self, ComponentType, TICEntry, TextureFormat, texture_header_index, texture_pair,
};

const MAGIC_NUMBER: [u8; 8] = PIPELINE_CACHE_MAGIC;
const INST_SIZE: usize = size_of::<u64>();
/// Bytes of the header before a graphics program
pub const NATIVE_HEADER_SIZE: u32 = size_of::<ProgramHeader>() as u32;

/// What C++ throws while a program is read, translated or built.
#[derive(Clone, Debug, PartialEq)]
pub enum ShaderError {
    /// `Shader::RuntimeError`, and `std::runtime_error`
    Runtime(String),
    /// `Shader::LogicError`
    Logic(String),
    /// `Shader::NotImplementedException`
    NotImplemented(String),
    /// Detached translation must retry on the GPU thread when a required input was not captured.
    DetachedShaderStateRequired,
    /// A cache record lacks a value its translation reads (FileEnvironment, without a guess). Not a
    /// translation error: the game's draw or dispatch translates the program from live state. Where
    /// the record was made decides what becomes of it (conclusive_for).
    ///
    /// C++ also says whether the load dropped the value as stale, for a rule of one title.
    MissingRecordedValue { recorded_read_properties: Option<u32>, message: String },
    /// A cache record lacks the native compute local memory layout its translation reads. The game's
    /// dispatch translates the program from live state.
    MissingLocalMemoryLayout,
    /// The refusal check_compute_handle_banks gives, with the bank it refused. A bound texture's bank is
    /// the launch's bound-buffer register, which the pipeline caches' lookup keys leave out, so a
    /// cached refusal of that bank is translated again when a dispatch sets a usable one
    /// (retryable_compute_handle_bank, retry_compute_handle_bank_refusal).
    ComputeHandleBank(u32),
    /// `Shader::Ampere::TrapGuardError`
    TrapGuard,
    /// `vk::Exception`
    Vulkan(ash::vk::Result),
}

impl ShaderError {
    /// Whether the record is incomplete for a host with these `read_properties`, as
    /// FileEnvironment::lacks_recorded_value tells after this read: made where translation reads
    /// the same values, or by a build that didn't record where. Otherwise the
    /// record was made where translation reads other values, and stays for that host.
    #[must_use]
    pub fn conclusive_for(&self, read_properties: u32) -> bool {
        match self {
            Self::MissingRecordedValue { recorded_read_properties, .. } => {
                recorded_read_properties.is_none_or(|recorded| recorded == read_properties)
            }
            _ => false,
        }
    }

    /// `catch (const Shader::Exception&)`
    #[must_use]
    pub fn is_shader_exception(&self) -> bool {
        !matches!(self, Self::DetachedShaderStateRequired | Self::Vulkan(_))
    }
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(message)
            | Self::Logic(message)
            | Self::NotImplemented(message)
            | Self::MissingRecordedValue { message, .. } => f.write_str(message),
            Self::DetachedShaderStateRequired => {
                f.write_str("Detached shader requires uncaptured guest state")
            }
            Self::MissingLocalMemoryLayout => f.write_str("Uncached native local memory layout"),
            Self::ComputeHandleBank(bank) => {
                write!(f, "Compute program reads a handle from constant buffer {bank}")
            }
            Self::TrapGuard => f.write_str("Native shader trap guard could not be verified"),
            Self::Vulkan(result) => write!(f, "{result}"),
        }
    }
}
impl std::error::Error for ShaderError {}

impl From<ash::vk::Result> for ShaderError {
    fn from(result: ash::vk::Result) -> Self {
        Self::Vulkan(result)
    }
}

pub type ShaderResult<T> = Result<T, ShaderError>;

macro_rules! runtime_error {
    ($($argument:tt)*) => { ShaderError::Runtime(format!($($argument)*)) };
}
pub(crate) use runtime_error;

/// `std::stop_source` and `std::stop_token`
#[derive(Clone, Debug, Default)]
pub struct StopToken(Arc<AtomicBool>);

impl StopToken {
    pub fn request_stop(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
    #[must_use]
    pub fn stop_requested(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
    #[must_use]
    pub fn flag(&self) -> &AtomicBool {
        &self.0
    }
}

/// `Shader::OutputTopology`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct OutputTopology(pub u32);

#[allow(non_upper_case_globals)]
impl OutputTopology {
    pub const PointList: Self = Self(1);
    pub const LineStrip: Self = Self(6);
    pub const TriangleStrip: Self = Self(7);
}

/// `Shader::ProgramHeader`. The console's has 32 words, of which the upstream reference keeps the 20 that Maxwell code has too.
///
/// Documentation in:
/// <http://download.nvidia.com/open-gpu-doc/Shader-Program-Header/1/Shader-Program-Header.html>
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct ProgramHeader {
    pub raw: [u32; 32],
}

impl ProgramHeader {
    const fn bits(&self, word: usize, offset: u32, count: u32) -> u32 {
        self.raw[word] >> offset & ((1 << count) - 1)
    }
    /// `common0`
    #[must_use]
    pub const fn shader_type(&self) -> u32 {
        self.bits(0, 10, 4)
    }
    #[must_use]
    pub const fn geometry_passthrough(&self) -> bool {
        self.bits(0, 24, 1) != 0
    }
    /// `common2`
    #[must_use]
    pub const fn threads_per_input_primitive(&self) -> u32 {
        self.bits(2, 24, 8)
    }
    /// `common3`
    #[must_use]
    pub const fn shader_local_memory_crs_size(&self) -> u32 {
        self.bits(3, 0, 24)
    }
    #[must_use]
    pub const fn output_topology(&self) -> OutputTopology {
        OutputTopology(self.bits(3, 24, 4))
    }
    /// `common4`
    #[must_use]
    pub const fn max_output_vertices(&self) -> u32 {
        self.bits(4, 0, 12)
    }
    /// `vtg.imap_generic_vector` and `ps.imap_generic_vector` begin at byte 24.
    #[must_use]
    pub const fn byte(&self, index: usize) -> u8 {
        (self.raw[index / 4] >> (index % 4 * 8)) as u8
    }
    /// `ps.omap.target`
    #[must_use]
    pub const fn omap_target(&self) -> u32 {
        self.raw[18]
    }
    #[must_use]
    pub const fn omap_sample_mask(&self) -> bool {
        self.bits(19, 0, 1) != 0
    }
    #[must_use]
    pub const fn omap_depth(&self) -> bool {
        self.bits(19, 1, 1) != 0
    }
    #[must_use]
    pub const fn local_memory_size(&self) -> u64 {
        self.bits(1, 0, 24) as u64 | (self.bits(2, 0, 24) as u64) << 24
    }

    fn from_bytes(bytes: &[u8; 128]) -> Self {
        let words = bytes.as_chunks::<4>().0;
        Self { raw: std::array::from_fn(|index| u32::from_le_bytes(words[index])) }
    }
}

/// `Shader::Environment`
pub trait Environment {
    /// The instructions of the program and its header, as the environment keeps them.
    fn code(&self) -> &[u64];

    fn read_instruction(&mut self, address: u32) -> ShaderResult<u64>;

    /// Translates a native Ampere branch target byte offset into its lowered Maxwell code offset
    /// via the appended native address map (upstream `Environment::TranslateProgramAddress`).
    fn translate_program_address(&self, address: u32) -> ShaderResult<u32> {
        Ok(address)
    }

    /// A Switch 2 native program. Its storage buffer pointers are raw 8-byte arguments in constant
    /// buffers, without the NVN descriptor layout.
    fn is_native_program(&self) -> bool {
        true
    }

    /// Native programs: whether the 8-byte constant at (index, offset) is a mapped GPU address.
    /// Native argument tables mix pointers with scalars (sizes, strides).
    fn is_cbuf_storage_buffer_pointer(&mut self, index: u32, offset: u32) -> ShaderResult<bool>;

    /// Native programs: whether the 8 bytes at `indirect` past the pointer at (index, offset) are
    /// a mapped GPU address (a pointer table the program loads its buffer pointer from).
    fn is_cbuf_indirect_storage_buffer_pointer(
        &mut self,
        index: u32,
        offset: u32,
        indirect: u32,
    ) -> ShaderResult<bool>;

    /// Native programs: (index, offset) slots classified as non-pointers because they were null.
    fn null_storage_pointer_slots(&self) -> Vec<(u32, u32)>;

    /// Native programs: the classified slots bound as storage buffer pointers, as the sorted keys
    /// of their classification (direct and pointer-table slots).
    fn mapped_storage_pointer_keys(&self) -> Vec<u64>;

    fn read_cbuf_value(&mut self, cbuf_index: u32, cbuf_offset: u32) -> ShaderResult<u32>;

    fn read_texture_type(&mut self, raw_handle: u32) -> ShaderResult<TextureType>;

    fn read_texture_pixel_format(&mut self, raw_handle: u32) -> ShaderResult<TexturePixelFormat>;

    fn is_texture_pixel_format_integer(&mut self, raw_handle: u32) -> ShaderResult<bool> {
        let format = self.read_texture_pixel_format(raw_handle)?;
        Ok(is_pixel_format_integer(PixelFormat::from_number(format.0)))
    }

    fn read_viewport_transform_state(&mut self) -> u32;

    fn texture_bound_buffer(&self) -> u32;

    /// Whether texture_bound_buffer() is the launch's bound-buffer register: false when a native
    /// program's lowering named the bank instead, None when the environment doesn't know.
    fn texture_bound_buffer_is_register(&self) -> Option<bool> {
        None
    }

    fn local_memory_size(&self) -> u32;

    /// Native compute local memory allocated at the top of its 24-bit address space.
    fn local_memory_high_size(&mut self) -> ShaderResult<u32>;

    fn shared_memory_size(&self) -> u32;

    fn workgroup_size(&self) -> [u32; 3];

    fn has_hle_macro_state(&self) -> bool;

    fn has_native_instructions(&self) -> bool {
        true
    }

    fn get_replace_const_buffer(&mut self, bank: u32, offset: u32) -> Option<ReplaceConstant>;

    /// The protected fields of the C++ class
    fn base(&self) -> &EnvironmentBase;

    fn sph(&self) -> &ProgramHeader {
        &self.base().sph
    }
    fn gp_passthrough_mask(&self) -> &[u32; 8] {
        &self.base().gp_passthrough_mask
    }
    fn shader_stage(&self) -> Stage {
        self.base().stage
    }
    fn start_address(&self) -> u32 {
        self.base().start_address
    }
    fn is_proprietary_driver(&self) -> bool {
        self.base().is_proprietary_driver
    }
    /// Task and mesh programs: SET_MESH_SHADER_A, SET_MESH_SHADER_B and SET_MESH_INIT_SHADER.
    fn mesh_registers(&self) -> &[u32; 3] {
        &self.base().mesh_registers
    }
    /// Mesh programs: the header of the pass-through geometry program bound with them, whose
    /// output map lists the per-primitive outputs.
    fn mesh_primitive_header(&self) -> &ProgramHeader {
        &self.base().mesh_primitive_header
    }
}

/// The fields of `Shader::Environment`. Its caches of words and handles belong to the recompiler's passes.
#[derive(Clone, Copy, Debug, Default)]
pub struct EnvironmentBase {
    pub sph: ProgramHeader,
    pub gp_passthrough_mask: [u32; 8],
    pub mesh_registers: [u32; 3],
    pub mesh_primitive_header: ProgramHeader,
    pub stage: Stage,
    pub start_address: u32,
    pub is_proprietary_driver: bool,
}

/// Constant buffer slots that held a null pointer when the program was translated and were
/// therefore not bound as storage buffers. A later non-null value makes the translation stale.
fn null_storage_pointer_slots(
    cbuf_values: &BTreeMap<u64, u32>,
    storage_pointer_types: &BTreeMap<u64, u8>,
) -> Vec<(u32, u32)> {
    let mut slots = Vec::new();
    for (&key, &kind) in storage_pointer_types {
        if kind != 0 || key >> 63 != 0 {
            continue;
        }
        if cbuf_values.get(&key) == Some(&0) && cbuf_values.get(&(key + 4)) == Some(&0) {
            slots.push(((key >> 32) as u32, key as u32));
        }
    }
    slots
}

fn mapped_storage_pointer_keys(storage_pointer_types: &BTreeMap<u64, u8>) -> Vec<u64> {
    let mapped = storage_pointer_types.iter().filter(|(_, kind)| **kind != 0);
    mapped.map(|(key, _)| *key).collect()
}

const fn make_cbuf_key(index: u32, offset: u32) -> u64 {
    (index as u64) << 32 | offset as u64
}

/// A constant buffer value translation never reads, as no constant buffer has this index: in each
/// environment of a record, the EnvironmentReadProperties of the host that made it.
const READ_PROPERTIES_KEY: u64 = make_cbuf_key(!0, 0);

/// Another such value: present in records whose texture types were read as read_texture_info reads
/// an empty descriptor now (a 2D texture). Records without it can hold a 1D type for the null
/// texture at handle 0.
const NULL_TEXTURE_2D_KEY: u64 = make_cbuf_key(!0, 1);
const LOCAL_MEMORY_HIGH_SIZE_KEY: u64 = make_cbuf_key(!0, 3);
/// How many of them a record has
const MARKER_VALUES: usize = 3;

/// The most values of a kind an environment of a record holds. Translation reads a few hundred at
/// most; a damaged count can't make a load allocate more than a few MB for them.
const MAX_RECORDED_VALUES: u64 = 1 << 16;

/// Pointer-table entries share the classification map with plain constant buffer pointers.
fn make_indirect_cbuf_key(index: u32, offset: u32, indirect: u32) -> u64 {
    1 << 63 | u64::from(indirect & 0x3f_ffff) << 40 | make_cbuf_key(index, offset)
}

fn convert_texture_type(entry: &TICEntry) -> TextureType {
    match entry.texture_type() {
        texture::TextureType::Texture1D => TextureType::Color1D,
        texture::TextureType::Texture2D | texture::TextureType::Texture2DNoMipmap => {
            if entry.normalized_coords() != 0 {
                TextureType::Color2D
            } else {
                TextureType::Color2DRect
            }
        }
        texture::TextureType::Texture3D => TextureType::Color3D,
        texture::TextureType::TextureCubemap => TextureType::ColorCube,
        texture::TextureType::Texture1DArray => TextureType::ColorArray1D,
        texture::TextureType::Texture2DArray => TextureType::ColorArray2D,
        texture::TextureType::Texture1DBuffer => TextureType::Buffer,
        texture::TextureType::TextureCubeArray => TextureType::ColorArrayCube,
        other => {
            log_error!("Invalid texture_type={}. Falling back to texture_type=Color2D", other.0);
            TextureType::Color2D
        }
    }
}

fn convert_texture_pixel_format(entry: &TICEntry) -> TexturePixelFormat {
    let format = pixel_format_from_texture_info(
        entry.format(),
        entry.r_type(),
        entry.g_type(),
        entry.b_type(),
        entry.a_type(),
        entry.srgb_conversion() != 0,
    );
    TexturePixelFormat(format as u32)
}

fn read_words<const N: usize>(
    gpu_memory: *mut MemoryManager<'static>,
    address: GPUVAddr,
) -> [u8; N] {
    let mut bytes = [0; N];
    // SAFETY: see GenericEnvironment::memory.
    unsafe { (*gpu_memory).read_block(address, &mut bytes) };
    bytes
}

/// Reads a native program a 4 KiB page at a time instead of one 16-byte instruction at a time.
/// Each page is read with read_block, so GPU-written code is flushed first, once per page instead
/// of once per instruction. An instruction that is not inside a fully mapped page is left to the
/// caller.
struct NativeInstructionReader<'a> {
    gpu_memory: &'a mut MemoryManager<'static>,
    page: Vec<u8>,
    page_begin: GPUVAddr,
    page_end: GPUVAddr,
}

impl<'a> NativeInstructionReader<'a> {
    const PAGE_SIZE: GPUVAddr = 0x1000;

    fn new(gpu_memory: &'a mut MemoryManager<'static>) -> Self {
        let page = vec![0; Self::PAGE_SIZE as usize];
        Self { gpu_memory, page, page_begin: 0, page_end: 0 }
    }

    /// The instruction at `address`, loading its page first if needed.
    /// None when the instruction is not inside a fully mapped page.
    fn try_read(&mut self, address: GPUVAddr) -> Option<Instruction> {
        if !self.holds(address) {
            self.load_from(address);
        }
        if !self.holds(address) {
            return None;
        }
        let at = (address - self.page_begin) as usize;
        let bytes = self.page[at..at + INSTRUCTION_SIZE].try_into().expect("an instruction");
        Some(instruction_from_bytes(&bytes))
    }

    fn holds(&self, address: GPUVAddr) -> bool {
        address >= self.page_begin && address + INSTRUCTION_SIZE as u64 <= self.page_end
    }

    /// Loads from `address` up to the next page boundary; loads nothing if that range is not
    /// fully mapped.
    fn load_from(&mut self, address: GPUVAddr) {
        let next_page = (address | (Self::PAGE_SIZE - 1)) + 1;
        let length = next_page - address;
        self.page_begin = address;
        self.page_end = address;
        if length >= INSTRUCTION_SIZE as u64
            && self.gpu_memory.is_fully_mapped_range(address, length as usize)
        {
            self.gpu_memory.read_block(address, &mut self.page[..length as usize]);
            self.page_end = next_page;
        }
    }
}

/// An environment keeps a pointer where C++ keeps one. It is followed only while the lookup or the build that made it runs,
/// or until `detach_from_live_state`.
fn erase(gpu_memory: &mut MemoryManager<'_>) -> *mut MemoryManager<'static> {
    std::ptr::from_mut(gpu_memory).cast()
}

/// `ReadTrapGuardConstant`: only a compute launch has an answer.
type TrapGuardReader<'a> = &'a mut dyn FnMut(u32, u32) -> Option<u32>;

/// What a graphics and a compute environment have in common. The reads that C++ makes virtual are
/// in the `impl_generic_environment` macro below, for both.
pub struct GenericEnvironment {
    pub base: EnvironmentBase,
    native_source_size: usize,
    lowered_native: Option<Arc<LoweredNativeCode>>,
    program_record: Option<Arc<shader_cache_v2::ProgramRecord>>,

    /// Its lifetime is that of the lookup or build that made the environment, see `erase`.
    gpu_memory: *mut MemoryManager<'static>,
    program_base: GPUVAddr,

    code: Vec<u64>,
    texture_types: BTreeMap<u32, TextureType>,
    texture_pixel_formats: BTreeMap<u32, TexturePixelFormat>,
    cbuf_values: BTreeMap<u64, u32>,
    /// is_cbuf_storage_buffer_pointer answers
    storage_pointer_types: BTreeMap<u64, u8>,
    detached_mapped_pointers: BTreeSet<u64>,
    detached_reads_only: bool,
    detached_pointers_preclassified: bool,
    cbuf_replacements: BTreeMap<u64, ReplaceConstant>,

    local_memory_size: u32,
    local_memory_high_size: u32,
    texture_bound: u32,
    shared_memory_size: u32,
    workgroup_size: [u32; 3],

    read_lowest: u32,
    read_highest: u32,

    cached_lowest: u32,
    cached_highest: u32,

    viewport_transform_state: u32,

    has_hle_engine_state: bool,
    texture_pool_flushed: bool,
    detached_tex_pool: Option<Arc<Vec<u8>>>,
}

// SAFETY: the pointer to graphics memory is only followed on the thread of the graphics processor, or while that thread waits
// for the translation. A detached environment answers from its snapshots.
unsafe impl Send for GenericEnvironment {}

impl Default for GenericEnvironment {
    fn default() -> Self {
        Self::new(std::ptr::null_mut(), 0, 0)
    }
}

impl GenericEnvironment {
    fn new(
        gpu_memory: *mut MemoryManager<'static>,
        program_base: GPUVAddr,
        start_address: u32,
    ) -> Self {
        Self {
            base: EnvironmentBase { start_address, ..EnvironmentBase::default() },
            native_source_size: 0,
            lowered_native: None,
            program_record: None,
            gpu_memory,
            program_base,
            code: Vec::new(),
            texture_types: BTreeMap::new(),
            texture_pixel_formats: BTreeMap::new(),
            cbuf_values: BTreeMap::new(),
            storage_pointer_types: BTreeMap::new(),
            detached_mapped_pointers: BTreeSet::new(),
            detached_reads_only: false,
            detached_pointers_preclassified: false,
            cbuf_replacements: BTreeMap::new(),
            local_memory_size: 0,
            local_memory_high_size: 0,
            texture_bound: 0,
            shared_memory_size: 0,
            workgroup_size: [0; 3],
            read_lowest: !0,
            read_highest: 0,
            cached_lowest: !0,
            cached_highest: 0,
            viewport_transform_state: 1,
            has_hle_engine_state: false,
            texture_pool_flushed: false,
            detached_tex_pool: None,
        }
    }

    fn memory(&self) -> &mut MemoryManager<'static> {
        // SAFETY: the memory of a channel outlives the environments of its draws, and the thread of the graphics processor
        // makes no other use of it while one of them reads.
        unsafe { &mut *self.gpu_memory }
    }

    fn is_mapped_pointer(&self, address: u64) -> bool {
        address != 0
            && self.memory().is_within_gpu_address_range(address)
            && self.memory().is_fully_mapped_range(address, 1)
    }

    fn read_instruction(&mut self, address: u32) -> ShaderResult<u64> {
        self.read_lowest = self.read_lowest.min(address);
        self.read_highest = self.read_highest.max(address);
        if address >= self.cached_lowest && address <= self.cached_highest {
            return Ok(self.code[(address - self.cached_lowest) as usize / INST_SIZE]);
        }
        Err(runtime_error!("Lowered native instruction address out of range: {address:#x}"))
    }

    fn translate_program_address(&self, address: u32) -> ShaderResult<u32> {
        if let Some(translated) = native_program_address(&self.code, address) {
            return Ok(translated);
        }
        if self.native_source_size != 0 || has_native_address_map(&self.code) {
            return Err(runtime_error!("Invalid native indirect branch address {address:#x}"));
        }
        Ok(address)
    }

    fn is_native_program(&self) -> bool {
        self.native_source_size != 0 || has_native_address_map(&self.code)
    }

    fn has_native_instructions(&self) -> bool {
        self.native_source_size != 0 || has_native_address_map(&self.code)
    }

    /// False when a native program's lowering named the bound buffer's bank (initialize_native_code).
    fn texture_bound_buffer_is_register(&self) -> Option<bool> {
        Some(self.lowered_native.as_ref().is_none_or(|lowered| lowered.texture_bound == !0))
    }

    /// Answers the classification of these keys (see mapped_storage_pointer_keys) as storage buffer
    /// pointers, whatever the slots hold now; called before the program is translated
    pub fn keep_storage_pointers(&mut self, keys: &[u64]) {
        for key in keys {
            self.storage_pointer_types.insert(*key, 1);
        }
    }

    #[must_use]
    pub fn analyze(&self) -> Option<u64> {
        Some(native_shader_hash(&self.code))
    }

    pub fn set_cached_size(&mut self, size_bytes: usize) -> ShaderResult<()> {
        if size_bytes != self.cached_size_bytes() {
            return Err(runtime_error!("Native shader changed while constructing pipeline"));
        }
        Ok(())
    }

    #[must_use]
    pub fn cached_size_words(&self) -> usize {
        self.cached_size_bytes() / INST_SIZE
    }

    #[must_use]
    pub fn cached_size_bytes(&self) -> usize {
        self.cached_highest as usize - self.cached_lowest as usize + INST_SIZE
    }

    #[must_use]
    pub fn read_size_bytes(&self) -> usize {
        self.read_highest as usize - self.read_lowest as usize + INST_SIZE
    }

    #[must_use]
    pub fn source_size_bytes(&self) -> usize {
        self.native_source_size
    }

    #[must_use]
    pub fn lowered_native(&self) -> Option<&Arc<LoweredNativeCode>> {
        self.lowered_native.as_ref()
    }

    /// The v2 cache record of the native program this environment lowered, once
    pub fn take_program_record(&mut self) -> Option<Arc<shader_cache_v2::ProgramRecord>> {
        self.program_record.take()
    }

    /// False for a program with more values of a kind than a cache record holds
    #[must_use]
    pub fn can_be_serialized(&self) -> bool {
        [
            self.texture_types.len(),
            self.texture_pixel_formats.len(),
            self.cbuf_values.len() + MARKER_VALUES,
            self.storage_pointer_types.len(),
            self.cbuf_replacements.len(),
        ]
        .iter()
        .all(|count| *count as u64 <= MAX_RECORDED_VALUES)
    }

    /// The texture descriptor pool was flushed on the GPU thread before this environment's
    /// translation moved to another thread, which may not flush: descriptors are read as they
    /// are in memory. Nothing can make the pool dirty again while the GPU thread waits for it.
    pub fn set_texture_pool_flushed(&mut self) {
        self.texture_pool_flushed = true;
    }

    /// Sets an immutable descriptor pool snapshot on the GPU
    /// thread so detached background translation reads descriptors without touching live guest
    /// memory.
    pub fn set_detached_texture_pool(&mut self, snapshot: Arc<Vec<u8>>) {
        self.detached_tex_pool = Some(snapshot);
        self.texture_pool_flushed = true;
    }

    #[must_use]
    pub fn code_guest_range(&self) -> (GPUVAddr, usize) {
        (self.program_base, self.native_source_size)
    }

    /// Writes the environment, with the host's HostTranslateInfo::environment_read_properties
    pub fn serialize(&self, file: &mut dyn Write, read_properties: u32) -> io::Result<()> {
        let mut out = Vec::new();
        let code_size = self.cached_size_bytes();
        for count in [
            code_size,
            self.texture_types.len(),
            self.texture_pixel_formats.len(),
            self.cbuf_values.len() + MARKER_VALUES,
            self.storage_pointer_types.len(),
            self.cbuf_replacements.len(),
        ] {
            out.extend((count as u64).to_le_bytes());
        }
        for word in [
            self.local_memory_size,
            self.texture_bound,
            self.base.start_address,
            self.cached_lowest,
            self.cached_highest,
            self.viewport_transform_state,
            self.base.stage as u32,
        ] {
            out.extend(word.to_le_bytes());
        }
        out.extend(&code_bytes(&self.code)[..code_size]);
        for (key, kind) in &self.texture_types {
            out.extend(key.to_le_bytes());
            out.extend((*kind as u32).to_le_bytes());
        }
        for (key, format) in &self.texture_pixel_formats {
            out.extend(key.to_le_bytes());
            out.extend(format.0.to_le_bytes());
        }
        let markers = [
            (READ_PROPERTIES_KEY, read_properties),
            (NULL_TEXTURE_2D_KEY, 1),
            (LOCAL_MEMORY_HIGH_SIZE_KEY, self.local_memory_high_size),
        ];
        for (key, value) in
            self.cbuf_values.iter().map(|(key, value)| (*key, *value)).chain(markers)
        {
            out.extend(key.to_le_bytes());
            out.extend(value.to_le_bytes());
        }
        for (key, kind) in &self.storage_pointer_types {
            out.extend(key.to_le_bytes());
            out.push(*kind);
        }
        for (key, value) in &self.cbuf_replacements {
            out.extend(key.to_le_bytes());
            out.extend((*value as u32).to_le_bytes());
        }
        let mut words =
            |words: &[u32]| words.iter().for_each(|word| out.extend(word.to_le_bytes()));
        if self.base.stage == Stage::Compute {
            words(&self.workgroup_size);
            words(&[self.shared_memory_size]);
        } else {
            words(&self.base.sph.raw);
            if self.base.stage == Stage::Geometry {
                words(&self.base.gp_passthrough_mask);
            }
            if matches!(self.base.stage, Stage::Task | Stage::Mesh) {
                words(&self.base.mesh_registers);
                words(&self.base.mesh_primitive_header.raw);
            }
        }
        file.write_all(&out)
    }

    fn read_texture_info(
        &self,
        tic_addr: GPUVAddr,
        tic_limit: u32,
        via_header_index: bool,
        raw: u32,
    ) -> ShaderResult<TICEntry> {
        if self.detached_reads_only && self.detached_tex_pool.is_none() {
            return Err(ShaderError::DetachedShaderStateRequired);
        }
        let handle = texture_pair(raw, via_header_index);
        let index = texture_header_index(handle.0, tic_limit);
        let null_2d_texture = || {
            let mut entry = TICEntry::default();
            entry.assign(0, 0, 7, TextureFormat::A8B8G8R8.0);
            for offset in [7, 10, 13, 16] {
                entry.assign(0, offset, 3, ComponentType::UNORM.0);
            }
            entry.assign(4, 23, 4, texture::TextureType::Texture2D.0);
            entry.assign(5, 31, 1, 1); // normalized_coords
            entry
        };
        if index > tic_limit {
            // Past the pool, the bytes are not a descriptor: reading them gave the shader a random
            // texture type and format. At draw time the texture cache binds the null view for such an
            // index (visit_image_view), so compile for what that view is: a plain 2D RGBA8 texture.
            static WARNINGS: AtomicU32 = AtomicU32::new(0);
            if WARNINGS.fetch_add(1, Ordering::Relaxed) < 16 {
                log_warning!(
                    "Texture handle {raw:#x} indexes past the descriptor pool \
                     (index {index} > limit {tic_limit}); using a null 2D texture"
                );
            }
            return Ok(null_2d_texture());
        }
        const SIZE: usize = size_of::<TICEntry>();
        let descriptor_addr = tic_addr + u64::from(index) * SIZE as u64;
        let mut bytes = [0; SIZE];
        if let Some(pool) = &self.detached_tex_pool {
            let offset = index as usize * SIZE;
            match pool.get(offset..offset + SIZE) {
                Some(descriptor) => bytes.copy_from_slice(descriptor),
                None => return Ok(null_2d_texture()),
            }
        } else if self.texture_pool_flushed {
            self.memory().read_block_unsafe(descriptor_addr, &mut bytes);
        } else {
            self.memory().read_block(descriptor_addr, &mut bytes);
        }
        let words = bytes.as_chunks::<8>().0;
        let entry = TICEntry { raw: std::array::from_fn(|at| u64::from_le_bytes(words[at])) };
        if entry.raw == [0; 4] || (entry.format().0 == 0 && entry.address() == 0) {
            // An empty descriptor (the null texture, handle 0 in NVN games): a game can draw with it
            // before it assigns the real texture, and the shader built for that draw is kept for the
            // pipeline. Read as it is, the zeroes say "1D texture", so a size query of a texture that
            // turns out 2D (it has no type of its own) got a null 1D view for good. Compile for a
            // plain 2D RGBA8 texture instead, as for an index past the pool.
            // A descriptor can also be empty by meaning rather than by bits: its format and image
            // address are zero while its other words are not. It is the same not-yet-assigned texture.
            return Ok(null_2d_texture());
        }
        Ok(entry)
    }

    /// Adopts an already lowered native program, or captures and lowers it when there is none.
    /// With a v2 cache, a captured program it holds a record of isn't lowered again.
    ///
    /// A native program is captured and lowered once, when the shader cache first meets it. The
    /// environments built later for its pipelines receive that result instead of lowering again.
    fn initialize_native_code(
        &mut self,
        lowered: Option<Arc<LoweredNativeCode>>,
        source_header_size: u32,
        geometry_stage: bool,
        cache_v2: Option<&shader_cache_v2::Cache>,
        read_trap_guard_constant: TrapGuardReader<'_>,
    ) -> ShaderResult<()> {
        let lowered = match lowered {
            Some(lowered) => lowered,
            None => self.lower_native_code(
                source_header_size,
                geometry_stage,
                cache_v2,
                read_trap_guard_constant,
            )?,
        };
        if !verify_trap_guards(&lowered.trap_prefix, read_trap_guard_constant) {
            return Err(ShaderError::TrapGuard);
        }
        if lowered.texture_bound != !0 {
            // Native TEX carries its cbuf index explicitly; TEXS obtains it from the environment.
            self.texture_bound = lowered.texture_bound;
        }
        self.native_source_size = lowered.source_size;
        self.code.clone_from(&lowered.code);
        self.cached_lowest = 0;
        self.cached_highest = ((self.code.len() - 1) * INST_SIZE) as u32;
        self.lowered_native = Some(lowered);
        Ok(())
    }

    fn lower_native_code(
        &mut self,
        source_header_size: u32,
        geometry_stage: bool,
        cache_v2: Option<&shader_cache_v2::Cache>,
        read_trap_guard_constant: TrapGuardReader<'_>,
    ) -> ShaderResult<Arc<LoweredNativeCode>> {
        let capture_begin = Instant::now();
        let native_code_address = self.program_base + u64::from(source_header_size);
        let mut native: Vec<Instruction> = Vec::new();
        let mut capture = ProgramCaptureState::default();
        let mut reader = NativeInstructionReader::new(self.memory());
        for index in 0..ProgramCaptureState::MAXIMUM_INSTRUCTIONS {
            let address = native_code_address + u64::from(index) * INSTRUCTION_SIZE as u64;
            let instruction = match reader.try_read(address) {
                Some(instruction) => instruction,
                None => {
                    // Not inside a fully mapped page: check and read this one instruction on its own.
                    if !reader.gpu_memory.is_fully_mapped_range(address, INSTRUCTION_SIZE) {
                        // The program may end before a branch target past its last EXIT (the capture
                        // can't tell); stop at the mapping's end and let the lowering judge what was
                        // captured.
                        if !native.is_empty() {
                            break;
                        }
                        return Err(runtime_error!(
                            "Unmapped native shader instruction at {address:#x}"
                        ));
                    }
                    let mut bytes = [0; INSTRUCTION_SIZE];
                    reader.gpu_memory.read_block(address, &mut bytes);
                    instruction_from_bytes(&bytes)
                }
            };
            native.push(instruction);
            match capture.observe(&instruction, index) {
                CaptureResult::InvalidTarget => {
                    let [a, b, c, d] = instruction.words;
                    return Err(runtime_error!(
                        "Native shader branch outside capture bounds at {native_code_address:#x} \
                         +{:#x} [{a:08x} {b:08x} {c:08x} {d:08x}] (no end found: farthest branch \
                         target {:#x}, call target {:#x}{})",
                        index * 16,
                        capture.last_forward_target() * 16,
                        capture.last_call_target() * 16,
                        if capture.computed_branch() { ", computed branch" } else { "" }
                    ));
                }
                CaptureResult::Complete => break,
                CaptureResult::Continue => {}
            }
        }
        let stage = self.base.stage;
        let verified_traps = native_trap_offsets(&native);
        let trap_count =
            verified_traps.last().map_or(0, |last| *last as usize / INSTRUCTION_SIZE + 1);
        if trap_count != 0
            && (stage != Stage::Compute
                || !verify_trap_guards(&native[..trap_count], read_trap_guard_constant))
        {
            return Err(ShaderError::TrapGuard);
        }
        let inputs = NativeLoweringInputs { geometry: geometry_stage, stage, native_code_address };
        let sph = self.base.sph;
        // A program the v2 cache holds a record of from this build's lowering is not lowered again:
        // the lowering depends on nothing else. Every check below still runs on its code.
        let found = cache_v2.map_or_else(shader_cache_v2::FoundProgram::default, |cache| {
            cache.find_program(&shader_cache_v2::make_program_key_inputs(
                stage,
                source_header_size,
                &sph,
                &native,
                &inputs,
                &verified_traps,
            ))
        });
        let lookup_end = Instant::now();
        let result = if let Some(cached) = found.code.clone() {
            cached
        } else {
            let lowered = lower_native_program(&native, &inputs);
            if !lowered.is_ok() {
                return Err(runtime_error!(
                    "Native shader lowering failed at {native_code_address:#x} +{:#x}: {}",
                    lowered.error_offset,
                    lowered.error
                ));
            }
            Arc::new(make_lowered_native_code(
                &native,
                &sph,
                source_header_size,
                &verified_traps,
                &lowered,
            ))
        };
        if let Some(cache) = cache_v2 {
            let lowering = if found.code.is_some() { Duration::ZERO } else { lookup_end.elapsed() };
            let lookup = lookup_end - capture_begin;
            cache.count_program(found.lookup, lookup.as_nanos() as u64, lowering.as_nanos() as u64);
        }
        if found.code.is_some() {
            log_debug!(
                "Native shader at {:#x} from its v2 record: {} source bytes",
                self.program_base,
                result.source_size
            );
            return Ok(result);
        }
        if cache_v2.is_some() {
            self.program_record = Some(Arc::new(shader_cache_v2::make_program_record(
                stage,
                source_header_size,
                &sph,
                &native,
                &inputs,
                &result,
            )));
        }
        log_debug!(
            "Captured native shader at {:#x}: {} source bytes",
            self.program_base,
            result.source_size
        );
        Ok(result)
    }
}

/// The virtual functions of GenericEnvironment. The two pointer questions call
/// `read_cbuf_value`, which graphics and compute answer apart.
macro_rules! impl_generic_environment {
    () => {
        fn code(&self) -> &[u64] {
            &self.generic.code
        }
        fn base(&self) -> &EnvironmentBase {
            &self.generic.base
        }
        fn read_instruction(&mut self, address: u32) -> ShaderResult<u64> {
            self.generic.read_instruction(address)
        }
        fn translate_program_address(&self, address: u32) -> ShaderResult<u32> {
            self.generic.translate_program_address(address)
        }
        fn is_native_program(&self) -> bool {
            self.generic.is_native_program()
        }
        fn has_native_instructions(&self) -> bool {
            self.generic.has_native_instructions()
        }
        fn texture_bound_buffer(&self) -> u32 {
            self.generic.texture_bound
        }
        fn texture_bound_buffer_is_register(&self) -> Option<bool> {
            self.generic.texture_bound_buffer_is_register()
        }
        fn local_memory_size(&self) -> u32 {
            self.generic.local_memory_size
        }
        fn local_memory_high_size(&mut self) -> ShaderResult<u32> {
            Ok(self.generic.local_memory_high_size)
        }
        fn shared_memory_size(&self) -> u32 {
            self.generic.shared_memory_size
        }
        fn workgroup_size(&self) -> [u32; 3] {
            self.generic.workgroup_size
        }
        fn has_hle_macro_state(&self) -> bool {
            self.generic.has_hle_engine_state
        }
        fn null_storage_pointer_slots(&self) -> Vec<(u32, u32)> {
            null_storage_pointer_slots(
                &self.generic.cbuf_values,
                &self.generic.storage_pointer_types,
            )
        }
        fn mapped_storage_pointer_keys(&self) -> Vec<u64> {
            mapped_storage_pointer_keys(&self.generic.storage_pointer_types)
        }

        fn is_cbuf_storage_buffer_pointer(
            &mut self,
            index: u32,
            offset: u32,
        ) -> ShaderResult<bool> {
            let key = make_cbuf_key(index, offset);
            if let Some(kind) = self.generic.storage_pointer_types.get(&key) {
                return Ok(*kind != 0);
            }
            if self.generic.detached_reads_only {
                if self.generic.detached_pointers_preclassified && offset % 8 == 0 {
                    // Read both words from the detached snapshot so cbuf_values matches synchronous
                    // translation and any out-of-range bank or released-snapshot check still fires.
                    self.read_cbuf_value(index, offset)?;
                    self.read_cbuf_value(index, offset + 4)?;
                    let mapped = self.generic.detached_mapped_pointers.contains(&key);
                    self.generic.storage_pointer_types.insert(key, u8::from(mapped));
                    return Ok(mapped);
                }
                return Err(ShaderError::DetachedShaderStateRequired);
            }
            let address = u64::from(self.read_cbuf_value(index, offset)?)
                | u64::from(self.read_cbuf_value(index, offset + 4)?) << 32;
            let mapped = self.generic.is_mapped_pointer(address);
            self.generic.storage_pointer_types.insert(key, u8::from(mapped));
            Ok(mapped)
        }

        fn is_cbuf_indirect_storage_buffer_pointer(
            &mut self,
            index: u32,
            offset: u32,
            indirect: u32,
        ) -> ShaderResult<bool> {
            let key = make_indirect_cbuf_key(index, offset, indirect);
            if let Some(kind) = self.generic.storage_pointer_types.get(&key) {
                return Ok(*kind != 0);
            }
            if self.generic.detached_reads_only {
                if self.generic.detached_pointers_preclassified
                    && offset % 8 == 0
                    && !self.is_cbuf_storage_buffer_pointer(index, offset)?
                {
                    self.generic.storage_pointer_types.insert(key, 0);
                    return Ok(false);
                }
                return Err(ShaderError::DetachedShaderStateRequired);
            }
            let mut mapped = false;
            if self.is_cbuf_storage_buffer_pointer(index, offset)? {
                let holder = u64::from(self.read_cbuf_value(index, offset)?)
                    | u64::from(self.read_cbuf_value(index, offset + 4)?) << 32;
                let entry = holder + u64::from(indirect);
                if self.generic.memory().is_fully_mapped_range(entry, size_of::<u64>()) {
                    let address = self.generic.memory().read_u64(entry);
                    mapped = self.generic.is_mapped_pointer(address);
                }
            }
            self.generic.storage_pointer_types.insert(key, u8::from(mapped));
            Ok(mapped)
        }
    };
}

#[derive(Clone, Copy, Default)]
struct DetachedConstBuffer {
    address: GPUVAddr,
    size: u32,
    offset: u32,
    enabled: bool,
}

pub struct GraphicsEnvironment {
    pub generic: GenericEnvironment,
    maxwell3d: *mut Maxwell3D,
    stage_index: usize,
    via_header_index: bool,
    tex_header_address: GPUVAddr,
    tex_header_limit: u32,
    detached_cbufs: [DetachedConstBuffer; maxwell::MAX_CONST_BUFFERS],
    detached_cbuf_data: Vec<u8>,
    /// `detached_root_tables`
    detached_root_tables: Option<Box<RootTables>>,
    detached_replace_table: BTreeMap<u64, HLEReplacementAttributeType>,
    is_detached: bool,
    detached_snapshots_released: bool,
}

// SAFETY: as for GenericEnvironment, and the pointer to the engine is null once the environment is detached.
unsafe impl Send for GraphicsEnvironment {}

impl Default for GraphicsEnvironment {
    fn default() -> Self {
        Self {
            generic: GenericEnvironment::default(),
            maxwell3d: std::ptr::null_mut(),
            stage_index: 0,
            via_header_index: false,
            tex_header_address: 0,
            tex_header_limit: 0,
            detached_cbufs: Default::default(),
            detached_cbuf_data: Vec::new(),
            detached_root_tables: None,
            detached_replace_table: BTreeMap::new(),
            is_detached: false,
            detached_snapshots_released: false,
        }
    }
}

/// The word of the root tables that bank 17 has at this offset
fn read_root_table(tables: &RootTables, cbuf_offset: u32) -> ShaderResult<u32> {
    let table = tables.tables.get(cbuf_offset as usize / 256);
    match table {
        Some(words) if cbuf_offset % 4 == 0 => Ok(words[cbuf_offset as usize % 256 / 4]),
        _ => Err(runtime_error!(
            "Root table {} offset {:#x} is outside the root tables",
            cbuf_offset / 256,
            cbuf_offset % 256
        )),
    }
}

impl GraphicsEnvironment {
    pub fn new(
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &mut MemoryManager<'_>,
        program: ShaderType,
        program_base: GPUVAddr,
        start_address: u32,
        lowered_native: Option<Arc<LoweredNativeCode>>,
        cache_v2: Option<&shader_cache_v2::Cache>,
    ) -> ShaderResult<Self> {
        let mut env = Self {
            generic: GenericEnvironment::new(erase(gpu_memory), program_base, start_address),
            maxwell3d,
            ..Self::default()
        };
        let regs = &maxwell3d.regs;
        let live_memory = env.generic.gpu_memory;
        let header = |address| ProgramHeader::from_bytes(&read_words(live_memory, address));
        let sph = header(program_base + u64::from(start_address));
        env.generic.base.sph = sph;
        env.generic.texture_bound = regs.bindless_texture_const_buffer_slot;
        let geometry = program == ShaderType::Geometry;
        // Task and mesh programs: the task in the vertex slot, its mesh program in the tessellation
        // slot (without a task, the mesh program is in the vertex slot).
        let mesh_slot = regs.is_mesh_enabled()
            && matches!(program, ShaderType::VertexB | ShaderType::Tessellation);
        let tessellation =
            matches!(program, ShaderType::TessellationInit | ShaderType::Tessellation)
                && sph.shader_type() == program.0;
        if !matches!(program, ShaderType::VertexB | ShaderType::Pixel)
            && !geometry
            && !mesh_slot
            && !tessellation
        {
            return Err(runtime_error!("Unsupported native graphics shader stage {}", program.0));
        }
        env.generic.base.gp_passthrough_mask = regs.post_vtg_shader_attrib_skip_mask;
        let (stage, stage_index) = match program {
            ShaderType::VertexA => (Stage::VertexA, 0),
            ShaderType::VertexB => (Stage::VertexB, 0),
            ShaderType::TessellationInit => (Stage::TessellationControl, 1),
            ShaderType::Tessellation => (Stage::TessellationEval, 2),
            ShaderType::Geometry => (Stage::Geometry, 3),
            ShaderType::Pixel => (Stage::Fragment, 4),
            _ => panic!("Invalid program={}", program.0),
        };
        env.generic.base.stage = stage;
        env.stage_index = stage_index;
        if mesh_slot {
            let has_task = regs.is_shader_config_enabled_type(ShaderType::Tessellation);
            let stage =
                if program == ShaderType::VertexB && has_task { Stage::Task } else { Stage::Mesh };
            env.generic.base.stage = stage;
            let reg_array = regs.reg_array();
            env.generic.base.mesh_registers = [
                reg_array[maxwell::MESH_SHADER_A],
                reg_array[maxwell::MESH_SHADER_B],
                reg_array[maxwell::MESH_INIT_SHADER],
            ];
            if stage == Stage::Mesh && regs.is_shader_config_enabled_type(ShaderType::Geometry) {
                let geometry_pipeline = &regs.pipelines[ShaderType::Geometry.0 as usize];
                let address = u64::from(geometry_pipeline.reserved[0] & 0xff) << 32
                    | u64::from(geometry_pipeline.reserved[1]);
                env.generic.base.mesh_primitive_header = header(address);
            }
        }
        env.generic.initialize_native_code(
            lowered_native,
            NATIVE_HEADER_SIZE,
            geometry,
            cache_v2,
            &mut |_, _| None,
        )?;
        let local_size = sph.local_memory_size();
        assert!(local_size <= u64::from(u32::MAX));
        env.generic.local_memory_size = local_size as u32 + sph.shader_local_memory_crs_size();
        env.generic.viewport_transform_state = regs.viewport_scale_offset_enabled;
        env.via_header_index = regs.sampler_binding == SamplerBinding::ViaHeaderBinding;
        env.tex_header_address = regs.tex_header.address();
        env.tex_header_limit = regs.tex_header.limit;
        env.generic.base.is_proprietary_driver = true;
        env.generic.has_hle_engine_state = maxwell3d.engine_state == EngineHint::OnHLEMacro;
        Ok(env)
    }

    fn maxwell3d(&self) -> &Maxwell3D {
        // SAFETY: as GenericEnvironment::memory.
        unsafe { &*self.maxwell3d }
    }

    /// Captures live Maxwell3D registers, replace table, root tables, texture descriptor pool
    /// snapshot, and all enabled constant buffers so translation can run on a background worker
    /// while the GPU thread continues. Returns false if any active state exceeds snapshotting
    /// limits and synchronous translation is required.
    pub fn detach_from_live_state(&mut self, tex_pool_snapshot: Option<Arc<Vec<u8>>>) -> bool {
        if self.is_detached {
            return true;
        }
        if self.maxwell3d.is_null() {
            return false;
        }
        // SAFETY: as GenericEnvironment::memory. The reference is not tied to self, which changes below.
        let maxwell3d = unsafe { &*self.maxwell3d };
        // SAFETY: as above.
        let gpu_memory = unsafe { &mut *self.generic.gpu_memory };
        let regs = &maxwell3d.regs;
        let stage_cbufs = &maxwell3d.state.shader_stages[self.stage_index].const_buffers;
        let mut total_cbuf_bytes = 0;
        for src in stage_cbufs {
            if !src.enabled || src.size == 0 {
                continue;
            }
            if src.size as usize > maxwell::MAX_CONST_BUFFER_SIZE {
                return false;
            }
            total_cbuf_bytes += src.size as usize;
        }

        let header_address = regs.tex_header.address();
        let header_limit = regs.tex_header.limit;
        let tex_pool_snapshot = match tex_pool_snapshot {
            Some(snapshot) => snapshot,
            None => {
                let pool_bytes = texture_pool_bytes(header_limit);
                let pool_last = texture_pool_last_address(header_address, header_limit);
                if !can_flush_texture_pool(header_limit)
                    || !pool_last.is_some_and(|last| gpu_memory.is_within_gpu_address_range(last))
                {
                    return false;
                }
                gpu_memory.flush_region(header_address, pool_bytes as usize);
                let mut snapshot = vec![0; pool_bytes as usize];
                gpu_memory.read_block_unsafe(header_address, &mut snapshot);
                Arc::new(snapshot)
            }
        };

        self.generic.viewport_transform_state = regs.viewport_scale_offset_enabled;
        self.via_header_index = regs.sampler_binding == SamplerBinding::ViaHeaderBinding;
        self.tex_header_address = header_address;
        self.tex_header_limit = header_limit;
        if self.generic.has_hle_engine_state {
            let table = maxwell3d.replace_table.iter();
            self.detached_replace_table = table.map(|(key, name)| (*key, *name)).collect();
        }
        self.detached_root_tables =
            maxwell3d.root_tables.loaded.then(|| Box::new(maxwell3d.root_tables.clone()));
        self.generic.set_detached_texture_pool(tex_pool_snapshot);

        self.detached_cbuf_data.resize(total_cbuf_bytes, 0);
        let mut cursor = 0;
        for (dst, src) in self.detached_cbufs.iter_mut().zip(stage_cbufs) {
            *dst = DetachedConstBuffer {
                address: src.address,
                size: if src.enabled { src.size } else { 0 },
                offset: 0,
                enabled: src.enabled,
            };
            if src.enabled && src.size > 0 {
                dst.offset = cursor as u32;
                // Match the synchronous read_u32 path, which reads guest memory without flushing
                // unrelated GPU-written constant buffers.
                let data = &mut self.detached_cbuf_data[cursor..cursor + src.size as usize];
                gpu_memory.read_block_unsafe(dst.address, data);
                cursor += dst.size as usize;
            }
        }
        self.generic.detached_mapped_pointers.clear();
        for (index, dst) in self.detached_cbufs.iter().enumerate() {
            if !dst.enabled || dst.size < 4 {
                continue;
            }
            let begin = dst.offset as usize;
            let data = &self.detached_cbuf_data[begin..begin + dst.size as usize];
            let (pointers, tail) = data.as_chunks::<8>();
            for (at, pointer) in pointers.iter().enumerate() {
                if self.generic.is_mapped_pointer(u64::from_le_bytes(*pointer)) {
                    let key = make_cbuf_key(index as u32, at as u32 * 8);
                    self.generic.detached_mapped_pointers.insert(key);
                }
            }
            if let Ok(low_word) = <[u8; 4]>::try_from(tail)
                && self.generic.is_mapped_pointer(u64::from(u32::from_le_bytes(low_word)))
            {
                let key = make_cbuf_key(index as u32, pointers.len() as u32 * 8);
                self.generic.detached_mapped_pointers.insert(key);
            }
        }
        if !self.detached_cbufs[17].enabled
            && let Some(root_tables) = &self.detached_root_tables
        {
            for (table, words) in root_tables.tables.iter().enumerate() {
                for (pair, [low, high]) in words.as_chunks::<2>().0.iter().enumerate() {
                    let address = u64::from(*low) | u64::from(*high) << 32;
                    if self.generic.is_mapped_pointer(address) {
                        let key = make_cbuf_key(17, (table * 256 + pair * 8) as u32);
                        self.generic.detached_mapped_pointers.insert(key);
                    }
                }
            }
        }
        self.generic.detached_pointers_preclassified = true;
        self.is_detached = true;
        self.generic.detached_reads_only = true;
        self.detached_snapshots_released = false;
        self.maxwell3d = std::ptr::null_mut();
        true
    }

    /// After translation, serialization needs only recorded answers, not the input snapshots.
    pub fn release_detached_snapshots(&mut self) {
        self.generic.detached_tex_pool = None;
        self.detached_cbuf_data = Vec::new();
        self.generic.detached_mapped_pointers.clear();
        self.generic.detached_pointers_preclassified = false;
        self.detached_snapshots_released = true;
    }

    #[must_use]
    pub fn detached_cbuf_bytes(&self) -> usize {
        self.detached_cbuf_data.len()
    }

    /// Takes the registers of the texture descriptors from the engine, unless detached
    fn update_texture_registers(&mut self) {
        if !self.is_detached && !self.maxwell3d.is_null() {
            let regs = &self.maxwell3d().regs;
            let (binding, address, limit) =
                (regs.sampler_binding, regs.tex_header.address(), regs.tex_header.limit);
            self.via_header_index = binding == SamplerBinding::ViaHeaderBinding;
            self.tex_header_address = address;
            self.tex_header_limit = limit;
        }
    }

    fn read_texture_entry(&mut self, handle: u32) -> ShaderResult<TICEntry> {
        self.update_texture_registers();
        self.generic.read_texture_info(
            self.tex_header_address,
            self.tex_header_limit,
            self.via_header_index,
            handle,
        )
    }

    fn read_detached_cbuf_value(&self, cbuf_index: u32, cbuf_offset: u32) -> ShaderResult<u32> {
        let Some(cbuf) = self.detached_cbufs.get(cbuf_index as usize) else {
            return Err(runtime_error!("Graphics program reads constant buffer {cbuf_index}"));
        };
        if cbuf_index == 17 && !cbuf.enabled {
            if self.detached_snapshots_released {
                return Err(ShaderError::DetachedShaderStateRequired);
            }
            if let Some(root_tables) = &self.detached_root_tables {
                return read_root_table(root_tables, cbuf_offset);
            }
            root_table_is_loaded(cbuf_offset)?;
        }
        if !cbuf.enabled || cbuf_offset >= cbuf.size {
            return Ok(0);
        }
        let begin = cbuf.offset as usize + cbuf_offset as usize;
        if cbuf.size - cbuf_offset < 4 {
            return Err(ShaderError::DetachedShaderStateRequired);
        }
        let word = self.detached_cbuf_data.get(begin..begin + 4);
        let word = word.ok_or(ShaderError::DetachedShaderStateRequired)?;
        Ok(u32::from_le_bytes(word.try_into().expect("four bytes")))
    }

    fn read_live_cbuf_value(&self, cbuf_index: u32, cbuf_offset: u32) -> ShaderResult<u32> {
        let maxwell3d = self.maxwell3d();
        let cbufs = &maxwell3d.state.shader_stages[self.stage_index].const_buffers;
        let Some(cbuf) = cbufs.get(cbuf_index as usize) else {
            return Err(runtime_error!("Graphics program reads constant buffer {cbuf_index}"));
        };
        // Banks 24-31 are bank 17 to the pipelines, table n at byte n * 256 (table 0 holds NVN2's push
        // constants). Games that use them do not bind bank 17: the guest writes the tables through
        // methods 0x504/0x508, and the buffer cache streams Maxwell3D::root_tables in its place. Read
        // the same words here so a pointer or handle kept in a table resolves to what the shader reads
        // at draw time instead of rejecting the program.
        if cbuf_index == 17 && !cbuf.enabled {
            if maxwell3d.root_tables.loaded {
                return read_root_table(&maxwell3d.root_tables, cbuf_offset);
            }
            // Nothing streams bank 17 before the first table load, so a table read cannot resolve.
            root_table_is_loaded(cbuf_offset)?;
        }
        if cbuf.enabled && cbuf_offset < cbuf.size {
            Ok(self.generic.memory().read_u32(cbuf.address + u64::from(cbuf_offset)))
        } else {
            Ok(0)
        }
    }
}

/// Before any root table is loaded, only table 0 reads, as zeros
fn root_table_is_loaded(cbuf_offset: u32) -> ShaderResult<()> {
    if cbuf_offset >= 256 {
        return Err(runtime_error!(
            "Root table {} offset {:#x} is read before any root table was loaded",
            cbuf_offset / 256,
            cbuf_offset % 256
        ));
    }
    Ok(())
}

impl Environment for GraphicsEnvironment {
    impl_generic_environment!();

    fn read_cbuf_value(&mut self, cbuf_index: u32, cbuf_offset: u32) -> ShaderResult<u32> {
        let key = make_cbuf_key(cbuf_index, cbuf_offset);
        if let Some(value) = self.generic.cbuf_values.get(&key) {
            return Ok(*value);
        }
        let value = if self.is_detached {
            self.read_detached_cbuf_value(cbuf_index, cbuf_offset)?
        } else {
            self.read_live_cbuf_value(cbuf_index, cbuf_offset)?
        };
        self.generic.cbuf_values.insert(key, value);
        Ok(value)
    }

    fn get_replace_const_buffer(&mut self, bank: u32, offset: u32) -> Option<ReplaceConstant> {
        if !self.generic.has_hle_engine_state {
            return None;
        }
        let key = make_cbuf_key(bank, offset);
        let name = if self.is_detached {
            self.detached_replace_table.get(&key).copied()
        } else {
            self.maxwell3d().replace_table.get(&key).copied()
        };
        let value = match name? {
            HLEReplacementAttributeType::BaseVertex => ReplaceConstant::BaseVertex,
            HLEReplacementAttributeType::BaseInstance => ReplaceConstant::BaseInstance,
            HLEReplacementAttributeType::DrawID => ReplaceConstant::DrawID,
        };
        self.generic.cbuf_replacements.entry(key).or_insert(value);
        Some(value)
    }

    fn read_texture_type(&mut self, handle: u32) -> ShaderResult<TextureType> {
        let result = convert_texture_type(&self.read_texture_entry(handle)?);
        self.generic.texture_types.entry(handle).or_insert(result);
        Ok(result)
    }

    fn read_texture_pixel_format(&mut self, handle: u32) -> ShaderResult<TexturePixelFormat> {
        let result = convert_texture_pixel_format(&self.read_texture_entry(handle)?);
        self.generic.texture_pixel_formats.entry(handle).or_insert(result);
        Ok(result)
    }

    fn read_viewport_transform_state(&mut self) -> u32 {
        if !self.is_detached && !self.maxwell3d.is_null() {
            self.generic.viewport_transform_state =
                self.maxwell3d().regs.viewport_scale_offset_enabled;
        }
        self.generic.viewport_transform_state
    }
}

pub struct ComputeEnvironment {
    pub generic: GenericEnvironment,
    kepler_compute: *mut KeplerCompute,
}

// SAFETY: as for GenericEnvironment.
unsafe impl Send for ComputeEnvironment {}

impl Default for ComputeEnvironment {
    fn default() -> Self {
        Self { generic: GenericEnvironment::default(), kepler_compute: std::ptr::null_mut() }
    }
}

impl ComputeEnvironment {
    pub fn new(
        kepler_compute: &mut KeplerCompute,
        gpu_memory: &mut MemoryManager<'_>,
        program_base: GPUVAddr,
        start_address: u32,
        lowered_native: Option<Arc<LoweredNativeCode>>,
        cache_v2: Option<&shader_cache_v2::Cache>,
    ) -> ShaderResult<Self> {
        let mut generic = GenericEnvironment::new(erase(gpu_memory), program_base, start_address);
        let qmd = &kepler_compute.launch_description;
        generic.base.stage = Stage::Compute;
        generic.local_memory_size = qmd.local_pos_alloc() + qmd.local_crs_alloc();
        generic.texture_bound = kepler_compute.regs.tex_cb_index;
        generic.shared_memory_size = qmd.shared_alloc();
        generic.workgroup_size = [qmd.block_dim_x(), qmd.block_dim_y(), qmd.block_dim_z()];
        // QMD v3 word 50 is the high local allocation, not the Maxwell call/return stack.
        generic.local_memory_high_size = qmd.local_crs_alloc();
        generic.base.is_proprietary_driver = true;
        generic.initialize_native_code(
            lowered_native,
            0,
            false,
            cache_v2,
            &mut |bank, offset| {
                read_native_guard_constant(kepler_compute, gpu_memory, bank, offset)
            },
        )?;
        // Match the upstream reference ComputeEnvironment: lowered native code begins with the 80-byte Maxwell SPH.
        generic.base.start_address =
            nx2_shader_recompiler::program_header::ProgramHeader::SIZE_BYTES as u32;
        Ok(Self { generic, kepler_compute })
    }

    fn kepler_compute(&self) -> &KeplerCompute {
        // SAFETY: as GenericEnvironment::memory.
        unsafe { &*self.kepler_compute }
    }

    fn read_texture_entry(&mut self, handle: u32) -> ShaderResult<TICEntry> {
        let tic = &self.kepler_compute().regs.tic;
        let linked_tsc = self.kepler_compute().launch_description.linked_tsc();
        self.generic.read_texture_info(tic.address(), tic.limit, linked_tsc, handle)
    }
}

pub fn read_native_guard_constant(
    compute: &KeplerCompute,
    memory: &mut MemoryManager<'_>,
    bank: u32,
    offset: u32,
) -> Option<u32> {
    let qmd = &compute.launch_description;
    let buffer = qmd.const_buffer_config.get(bank as usize)?;
    if qmd.const_buffer_enable_mask() >> bank & 1 == 0 {
        return None;
    }
    let address = buffer.address().checked_add(u64::from(offset))?;
    if offset % 4 != 0
        || offset > buffer.size()
        || buffer.size() - offset < 4
        || !memory.is_fully_mapped_range(address, size_of::<u32>())
    {
        return None;
    }
    if let Some(saved) = compute.replay_constant_u32(address) {
        return Some(saved);
    }
    let mut bytes = [0; 4];
    memory.read_block(address, &mut bytes);
    Some(u32::from_le_bytes(bytes))
}

impl Environment for ComputeEnvironment {
    impl_generic_environment!();

    fn read_cbuf_value(&mut self, cbuf_index: u32, cbuf_offset: u32) -> ShaderResult<u32> {
        let kepler_compute = self.kepler_compute();
        let qmd = &kepler_compute.launch_description;
        let Some(cbuf) = qmd.const_buffer_config.get(cbuf_index as usize) else {
            return Err(runtime_error!("Compute program reads constant buffer {cbuf_index}"));
        };
        let enabled = (qmd.const_buffer_enable_mask() >> cbuf_index) & 1 != 0;
        let mut value = 0;
        if enabled && cbuf_offset < cbuf.size() {
            let address = cbuf.address() + u64::from(cbuf_offset);
            let saved = kepler_compute.replay_constant_u32(address);
            value = saved.unwrap_or_else(|| self.generic.memory().read_u32(address));
        }
        self.generic.cbuf_values.entry(make_cbuf_key(cbuf_index, cbuf_offset)).or_insert(value);
        Ok(value)
    }

    fn get_replace_const_buffer(&mut self, _bank: u32, _offset: u32) -> Option<ReplaceConstant> {
        None
    }

    fn read_texture_type(&mut self, handle: u32) -> ShaderResult<TextureType> {
        let result = convert_texture_type(&self.read_texture_entry(handle)?);
        self.generic.texture_types.entry(handle).or_insert(result);
        Ok(result)
    }

    fn read_texture_pixel_format(&mut self, handle: u32) -> ShaderResult<TexturePixelFormat> {
        let result = convert_texture_pixel_format(&self.read_texture_entry(handle)?);
        self.generic.texture_pixel_formats.entry(handle).or_insert(result);
        Ok(result)
    }

    fn read_viewport_transform_state(&mut self) -> u32 {
        self.generic.viewport_transform_state
    }
}

/// Answers for reads a FileEnvironment has no record of (shader precache: programs from the game
/// files, never run, converted only to fill the driver's cache). Without it a missing read is an
/// error.
#[derive(Clone, Copy, Debug)]
pub struct GuessMissing {
    /// Constant buffer 0 (driver constants, descriptor handles)
    pub cbuf_bank0: u32,
    /// Other constant buffers (game constants)
    pub cbuf_other: u32,
    pub texture_type: TextureType,
    pub pixel_format: TexturePixelFormat,
    /// Bank 0 holds storage pointers
    pub storage_pointer_bank0: bool,
    /// Banks 1-4 don't
    pub storage_pointer_other: bool,
}

impl Default for GuessMissing {
    fn default() -> Self {
        Self {
            cbuf_bank0: 0x1000_0000,
            cbuf_other: 0,
            texture_type: TextureType::ColorArray2D,
            pixel_format: TexturePixelFormat(16),
            storage_pointer_bank0: true,
            storage_pointer_other: false,
        }
    }
}

/// A stream that a pipeline cache is read from
pub trait PipelineStream: Read + Seek {}
impl<T: Read + Seek> PipelineStream for T {}

/// `std::ios_base::failure`: a damaged record
fn failure(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub fn read_array<const N: usize>(file: &mut dyn PipelineStream) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    file.read_exact(&mut bytes)?;
    Ok(bytes)
}
fn read_u32(file: &mut dyn PipelineStream) -> io::Result<u32> {
    read_array(file).map(u32::from_le_bytes)
}
fn read_u64(file: &mut dyn PipelineStream) -> io::Result<u64> {
    read_array(file).map(u64::from_le_bytes)
}
fn read_u32s<const N: usize>(file: &mut dyn PipelineStream) -> io::Result<[u32; N]> {
    let mut words = [0; N];
    for word in &mut words {
        *word = read_u32(file)?;
    }
    Ok(words)
}

#[derive(Default)]
pub struct FileEnvironment {
    base: EnvironmentBase,
    code: Vec<u64>,
    texture_types: BTreeMap<u32, TextureType>,
    texture_pixel_formats: BTreeMap<u32, TexturePixelFormat>,
    cbuf_values: BTreeMap<u64, u32>,
    storage_pointer_types: BTreeMap<u64, u8>,
    cbuf_replacements: BTreeMap<u64, ReplaceConstant>,
    workgroup_size: [u32; 3],
    local_memory_size: u32,
    local_memory_high_size: Option<u32>,
    shared_memory_size: u32,
    texture_bound: u32,
    read_lowest: u32,
    read_highest: u32,
    viewport_transform_state: u32,
    guess: Option<GuessMissing>,
    /// The EnvironmentReadProperties of the host that made the record, when its build wrote them
    recorded_read_properties: Option<u32>,
    lacks_recorded_value: bool,
    lacks_local_memory_layout: bool,
}

impl FileEnvironment {
    /// Missing reads get these answers instead of an error.
    pub fn set_guess_missing(&mut self, guess: Option<GuessMissing>) {
        self.guess = guess;
    }

    /// Reads an environment that must end before `end`, the end of the file
    pub fn deserialize(&mut self, file: &mut dyn PipelineStream, end: u64) -> io::Result<()> {
        let code_size = read_u64(file)?;
        let num_texture_types = read_u64(file)?;
        let num_texture_pixel_formats = read_u64(file)?;
        let num_cbuf_values = read_u64(file)?;
        let num_storage_pointer_types = read_u64(file)?;
        let num_cbuf_replacement_values = read_u64(file)?;
        self.local_memory_size = read_u32(file)?;
        self.texture_bound = read_u32(file)?;
        self.base.start_address = read_u32(file)?;
        self.read_lowest = read_u32(file)?;
        self.read_highest = read_u32(file)?;
        self.viewport_transform_state = read_u32(file)?;
        self.base.stage = Stage::from_u32(read_u32(file)?)
            .ok_or_else(|| failure("Invalid shader stage in the pipeline cache"))?;
        // A damaged record can hold any count. Each environment holds the code of its address range
        // and no more than MAX_RECORDED_VALUES values of a kind, and what it claims must fit in the
        // file: all are checked before anything is allocated or read.
        if self.read_highest < self.read_lowest
            || code_size
                != u64::from(self.read_highest) - u64::from(self.read_lowest) + INST_SIZE as u64
        {
            return Err(failure("Shader environment code doesn't match its address range"));
        }
        let counts = [
            num_texture_types,
            num_texture_pixel_formats,
            num_cbuf_values,
            num_storage_pointer_types,
            num_cbuf_replacement_values,
        ];
        if counts.iter().any(|count| *count > MAX_RECORDED_VALUES) {
            return Err(failure("Too many values in a shader environment"));
        }
        let mut left = end.saturating_sub(file.stream_position()?);
        let sizes = [(code_size, 1), (counts[0], 8), (counts[1], 8), (counts[2], 12)];
        for (count, entry_size) in sizes.into_iter().chain([(counts[3], 9), (counts[4], 12)]) {
            if count > left / entry_size {
                return Err(failure("Shader environment past the end of the pipeline cache"));
            }
            left -= count * entry_size;
        }
        let mut bytes = vec![0; (code_size as usize).next_multiple_of(INST_SIZE)];
        file.read_exact(&mut bytes[..code_size as usize])?;
        let words = bytes.as_chunks::<INST_SIZE>().0;
        self.code = words.iter().map(|word| u64::from_le_bytes(*word)).collect();
        for _ in 0..num_texture_types {
            let key = read_u32(file)?;
            let kind = TextureType::from_u32(read_u32(file)?)
                .ok_or_else(|| failure("Invalid texture type in the pipeline cache"))?;
            self.texture_types.entry(key).or_insert(kind);
        }
        for _ in 0..num_texture_pixel_formats {
            let key = read_u32(file)?;
            let format = TexturePixelFormat(read_u32(file)?);
            self.texture_pixel_formats.entry(key).or_insert(format);
        }
        for _ in 0..num_cbuf_values {
            let key = read_u64(file)?;
            let value = read_u32(file)?;
            self.cbuf_values.entry(key).or_insert(value);
        }
        self.recorded_read_properties = self.cbuf_values.remove(&READ_PROPERTIES_KEY);
        if let Some(size) = self.cbuf_values.remove(&LOCAL_MEMORY_HIGH_SIZE_KEY) {
            if size > self.local_memory_size || size >= 1 << 24 {
                return Err(failure("Invalid high local memory allocation"));
            }
            self.local_memory_high_size = Some(size);
        }
        if self.cbuf_values.remove(&NULL_TEXTURE_2D_KEY).is_none() {
            // An older build read every empty descriptor as 1D, whatever its index, or
            // the game binds a real 1D texture there: the record can't tell. Drop every 1D type, so
            // that the pipeline is built again from the game (lacks_recorded_value).
            self.texture_types.retain(|_, kind| *kind != TextureType::Color1D);
        }
        for _ in 0..num_storage_pointer_types {
            let key = read_u64(file)?;
            let [value] = read_array(file)?;
            self.storage_pointer_types.entry(key).or_insert(value);
        }
        for _ in 0..num_cbuf_replacement_values {
            let key = read_u64(file)?;
            let value = match read_u32(file)? {
                0 => ReplaceConstant::BaseInstance,
                1 => ReplaceConstant::BaseVertex,
                2 => ReplaceConstant::DrawID,
                _ => return Err(failure("Invalid replacement in the pipeline cache")),
            };
            self.cbuf_replacements.entry(key).or_insert(value);
        }
        if self.base.stage == Stage::Compute {
            self.workgroup_size = read_u32s(file)?;
            self.shared_memory_size = read_u32(file)?;
        } else {
            self.base.sph.raw = read_u32s(file)?;
            if self.base.stage == Stage::Geometry {
                self.base.gp_passthrough_mask = read_u32s(file)?;
            }
            if matches!(self.base.stage, Stage::Task | Stage::Mesh) {
                self.base.mesh_registers = read_u32s(file)?;
                self.base.mesh_primitive_header.raw = read_u32s(file)?;
            }
        }
        // Native programs fold bank 1 reads as they did when they were built.
        self.base.is_proprietary_driver = true;
        Ok(())
    }

    #[must_use]
    pub fn memory_size(&self) -> usize {
        fn map_bytes<K, V>(map: &BTreeMap<K, V>) -> usize {
            (map.len() + 1) * (size_of::<(K, V)>() + 2)
        }
        size_of::<Self>()
            + self.code.capacity() * size_of::<u64>()
            + map_bytes(&self.texture_types)
            + map_bytes(&self.texture_pixel_formats)
            + map_bytes(&self.cbuf_values)
            + map_bytes(&self.storage_pointer_types)
            + map_bytes(&self.cbuf_replacements)
    }

    /// The recorded high allocation, which records from before it was recorded lack.
    #[must_use]
    pub fn recorded_local_memory_high_size(&self) -> Option<u32> {
        self.local_memory_high_size
    }

    /// Whether a native compute translation asked for the local memory layout the record lacks
    #[must_use]
    pub fn lacks_local_memory_layout(&self) -> bool {
        self.lacks_local_memory_layout
    }

    /// Whether the translator asked for a value the record lacks, wherever the record was made
    #[must_use]
    pub fn asked_missing_value(&self) -> bool {
        self.lacks_recorded_value || self.lacks_local_memory_layout
    }

    /// Whether the translator asked for a constant buffer value, texture or pointer classification
    /// the record lacks, while the record was made where translation reads the same values (with
    /// these `read_properties`, see HostTranslateInfo::environment_read_properties) or by a
    /// build that didn't record where: then it was made before the translator read the value. A
    /// record made where they differ can lack it and hold all that translation reads there.
    #[must_use]
    pub fn lacks_recorded_value(&self, read_properties: u32) -> bool {
        self.lacks_local_memory_layout
            || (self.lacks_recorded_value
                && self.recorded_read_properties.is_none_or(|recorded| recorded == read_properties))
    }

    fn missing(&mut self, message: String) -> ShaderError {
        self.lacks_recorded_value = true;
        ShaderError::MissingRecordedValue {
            recorded_read_properties: self.recorded_read_properties,
            message,
        }
    }

    fn storage_pointer(&mut self, key: u64, index: u32, what: String) -> ShaderResult<bool> {
        match (self.storage_pointer_types.get(&key), &self.guess) {
            (Some(kind), _) => Ok(*kind != 0),
            (None, Some(guess)) if index == 0 => Ok(guess.storage_pointer_bank0),
            (None, Some(guess)) => Ok(guess.storage_pointer_other),
            (None, None) => Err(self.missing(what)),
        }
    }
}

impl Environment for FileEnvironment {
    fn code(&self) -> &[u64] {
        &self.code
    }
    fn base(&self) -> &EnvironmentBase {
        &self.base
    }

    fn null_storage_pointer_slots(&self) -> Vec<(u32, u32)> {
        null_storage_pointer_slots(&self.cbuf_values, &self.storage_pointer_types)
    }
    fn mapped_storage_pointer_keys(&self) -> Vec<u64> {
        mapped_storage_pointer_keys(&self.storage_pointer_types)
    }

    /// Recorded classification of the constant buffer word at `index`/`offset` as a storage buffer
    /// pointer. Without a record, the guess when one is set, else an error.
    fn is_cbuf_storage_buffer_pointer(&mut self, index: u32, offset: u32) -> ShaderResult<bool> {
        self.storage_pointer(
            make_cbuf_key(index, offset),
            index,
            format!("Uncached storage pointer classification of cbuf {index} offset {offset:#x}"),
        )
    }

    /// Same as is_cbuf_storage_buffer_pointer for a pointer read through an indirect table.
    fn is_cbuf_indirect_storage_buffer_pointer(
        &mut self,
        index: u32,
        offset: u32,
        indirect: u32,
    ) -> ShaderResult<bool> {
        self.storage_pointer(
            make_indirect_cbuf_key(index, offset, indirect),
            index,
            format!(
                "Uncached storage pointer table classification of cbuf {index} \
                 offset {offset:#x} entry {indirect:#x}"
            ),
        )
    }

    fn read_instruction(&mut self, address: u32) -> ShaderResult<u64> {
        if address < self.read_lowest || address > self.read_highest {
            return Err(ShaderError::Logic(format!("Out of bounds address {address}")));
        }
        Ok(self.code[(address - self.read_lowest) as usize / INST_SIZE])
    }

    fn translate_program_address(&self, address: u32) -> ShaderResult<u32> {
        if let Some(translated) = native_program_address(&self.code, address) {
            return Ok(translated);
        }
        if has_native_address_map(&self.code) {
            return Err(runtime_error!("Invalid native indirect branch address {address:#x}"));
        }
        Ok(address)
    }

    fn is_native_program(&self) -> bool {
        has_native_address_map(&self.code)
    }

    fn has_native_instructions(&self) -> bool {
        has_native_address_map(&self.code)
    }

    /// Recorded constant buffer value at `cbuf_index`/`cbuf_offset`. Without a record, the guess when
    /// one is set, else an error.
    fn read_cbuf_value(&mut self, cbuf_index: u32, cbuf_offset: u32) -> ShaderResult<u32> {
        match (self.cbuf_values.get(&make_cbuf_key(cbuf_index, cbuf_offset)), &self.guess) {
            (Some(value), _) => Ok(*value),
            (None, Some(guess)) if cbuf_index == 0 => Ok(guess.cbuf_bank0),
            (None, Some(guess)) => Ok(guess.cbuf_other),
            // Not "constant buffer": ShaderCache tells errors that say it apart.
            (None, None) => {
                Err(self
                    .missing(format!("Uncached read cbuf {cbuf_index} offset {cbuf_offset:#x}")))
            }
        }
    }

    /// Recorded texture type of `handle`. Without a record, the guess when one is set, else an error.
    fn read_texture_type(&mut self, handle: u32) -> ShaderResult<TextureType> {
        match (self.texture_types.get(&handle), &self.guess) {
            (Some(kind), _) => Ok(*kind),
            (None, Some(guess)) => Ok(guess.texture_type),
            (None, None) => {
                Err(self.missing(format!("Uncached read texture type of handle {handle:#x}")))
            }
        }
    }

    /// Recorded texture pixel format of `handle`. Without a record, the guess when one is set, else
    /// an error.
    fn read_texture_pixel_format(&mut self, handle: u32) -> ShaderResult<TexturePixelFormat> {
        match (self.texture_pixel_formats.get(&handle), &self.guess) {
            (Some(format), _) => Ok(*format),
            (None, Some(guess)) => Ok(guess.pixel_format),
            (None, None) => {
                Err(self
                    .missing(format!("Uncached read texture pixel format of handle {handle:#x}")))
            }
        }
    }

    fn read_viewport_transform_state(&mut self) -> u32 {
        self.viewport_transform_state
    }
    fn local_memory_size(&self) -> u32 {
        self.local_memory_size
    }
    fn local_memory_high_size(&mut self) -> ShaderResult<u32> {
        self.local_memory_high_size.ok_or_else(|| {
            // Older captures kept only low + high, which cannot identify either address range.
            self.lacks_local_memory_layout = true;
            ShaderError::MissingLocalMemoryLayout
        })
    }
    fn shared_memory_size(&self) -> u32 {
        self.shared_memory_size
    }
    fn texture_bound_buffer(&self) -> u32 {
        self.texture_bound
    }
    fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }
    fn has_hle_macro_state(&self) -> bool {
        !self.cbuf_replacements.is_empty()
    }
    fn get_replace_const_buffer(&mut self, bank: u32, offset: u32) -> Option<ReplaceConstant> {
        self.cbuf_replacements.get(&make_cbuf_key(bank, offset)).copied()
    }
}

/// Where a pipeline is in a cache file, from its environment count to the end of its key, and a
/// hash of those bytes: a rewrite removes it only while the file still holds them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineRecord {
    pub begin: u64,
    pub end: u64,
    pub hash: u64,
    /// For a record removed as a copy, where the earlier record with the same bytes begins (else 0)
    pub copy_of: u64,
}

// Beside a cache file: the rewrite being written, and the size the cache had when rewriting it
// last failed
fn rewrite_path(filename: &Path) -> PathBuf {
    with_suffix(filename, ".tmp")
}
fn failed_rewrite_path(filename: &Path) -> PathBuf {
    with_suffix(filename, ".rewrite-failed")
}

fn resize_file(filename: &Path, size: u64) -> io::Result<()> {
    OpenOptions::new().write(true).open(filename)?.set_len(size)
}

/// Appends a record with the host's HostTranslateInfo::environment_read_properties, holding
/// the cache's lock (see pipeline_cache_lock_path). `key` is the bytes of the pipeline's key.
pub fn serialize_pipeline(
    key: &[u8],
    envs: &[&GenericEnvironment],
    filename: &Path,
    cache_version: u32,
    read_properties: u32,
) {
    // Another emulator loading the cache, appending to it or rewriting it goes first. One that
    // keeps it through the whole wait (see PIPELINE_CACHE_LOCK_WAIT) may change the file at any time:
    // the pipeline is recorded when a later boot builds it again.
    let lock = FileLock::new(&pipeline_cache_lock_path(filename), PIPELINE_CACHE_LOCK_WAIT, None);
    if lock.busy() {
        return;
    }
    let opened = OpenOptions::new().append(true).create(true).open(filename);
    let opened = opened.and_then(|file| Ok((file.metadata()?.len(), file)));
    let Ok((size, mut file)) = opened else {
        log_error!("Failed to open pipeline cache file {}", filename.display());
        return;
    };
    let mut write = || -> io::Result<()> {
        if size == 0 {
            // Write header
            file.write_all(&MAGIC_NUMBER)?;
            file.write_all(&cache_version.to_le_bytes())?;
        }
        let payload = serialize_pipeline_payload(key, envs, read_properties);
        file.write_all(&payload)
    };
    if let Err(error) = write() {
        log_error!("{error}");
        // Cut off the part of the record that was written (a full disk), so that the next one
        // follows complete records.
        if let Err(error) = resize_file(filename, size) {
            log_error!(
                "Failed to cut pipeline cache file {} back to {size} bytes: {error}",
                filename.display()
            );
        }
    }
}

/// Reads the key that ends a record, and keeps it with the record's environment
pub type LoadCompute<'a> =
    &'a mut dyn FnMut(&mut dyn PipelineStream, FileEnvironment) -> io::Result<()>;
/// The same for a graphics record, which has an environment for each program
pub type LoadGraphics<'a> =
    &'a mut dyn FnMut(&mut dyn PipelineStream, Vec<FileEnvironment>) -> io::Result<()>;

/// Reads the environments of the record at the stream's position and passes them to the callback of
/// their kind, which reads the key
fn read_pipeline_environments(
    file: &mut dyn PipelineStream,
    end: u64,
    load_compute: LoadCompute<'_>,
    load_graphics: LoadGraphics<'_>,
) -> io::Result<()> {
    let num_envs = read_u32(file)? as usize;
    if num_envs == 0 || num_envs > maxwell::MAX_SHADER_PROGRAM {
        return Err(failure("Invalid number of shader environments"));
    }
    let mut envs = Vec::with_capacity(num_envs);
    for _ in 0..num_envs {
        let mut env = FileEnvironment::default();
        env.deserialize(file, end)?;
        envs.push(env);
    }
    // A compute record holds one environment, a graphics record no compute one.
    let is_compute = |env: &FileEnvironment| env.shader_stage() == Stage::Compute;
    let compute = is_compute(&envs[0]);
    if if compute { num_envs != 1 } else { envs.iter().any(is_compute) } {
        return Err(failure("Invalid shader stages in the pipeline cache"));
    }
    if compute { load_compute(file, envs.remove(0)) } else { load_graphics(file, envs) }
}

/// load_pipelines, holding the cache's lock when `locked`
fn read_pipelines(
    stop_loading: &StopToken,
    filename: &Path,
    expected_cache_version: u32,
    locked: bool,
    load_compute: LoadCompute<'_>,
    load_graphics: LoadGraphics<'_>,
) -> io::Result<()> {
    let Ok(file) = File::open(filename) else {
        return Ok(());
    };
    let end = file.metadata()?.len();
    let mut file = BufReader::new(file);
    let magic_number: [u8; 8] = read_array(&mut file)?;
    let cache_version = read_u32(&mut file)?;
    if magic_number != MAGIC_NUMBER || cache_version != expected_cache_version {
        drop(file);
        if fs::remove_file(filename).is_ok() {
            if magic_number != MAGIC_NUMBER {
                log_error!("Invalid pipeline cache file");
            }
            if cache_version != expected_cache_version {
                log_info!("Deleting old pipeline cache");
            }
        } else {
            log_error!(
                "Invalid pipeline cache file and failed to delete it in \"{}\"",
                filename.display()
            );
        }
        return Ok(());
    }
    // Where the record being read begins: the end of the complete records
    let mut record_begin = file.stream_position()?;
    while record_begin != end {
        if stop_loading.stop_requested() {
            return Ok(());
        }
        let read = read_pipeline_environments(&mut file, end, load_compute, load_graphics);
        if let Err(error) = read {
            // Keep the records before the damaged one (one cut short by a crash or a full disk): the
            // next record is appended after them.
            log_error!("{error}");
            drop(file);
            if !locked {
                // Another emulator may be appending it: a load that holds the lock cuts it off.
                return Ok(());
            }
            match resize_file(filename, record_begin) {
                // The file stays: the records before it still load, and the next load tries again.
                Err(error) => log_error!(
                    "Failed to cut pipeline cache file {} back to {record_begin} bytes: {error}",
                    filename.display()
                ),
                Ok(()) => log_warning!(
                    "Dropped the damaged pipeline cache record at byte {record_begin} and the {} \
                     bytes after it",
                    end.saturating_sub(record_begin)
                ),
            }
            return Ok(());
        }
        record_begin = file.stream_position()?;
    }
    Ok(())
}

/// Reads the pipelines of a cache file. The callbacks read the key that ends each record first, so
/// that a record cut short fails before it is built. A damaged record is dropped with the records
/// after it, and the file is cut back to the complete records before it. The load holds the cache's
/// lock throughout (waiting for it as PIPELINE_CACHE_LOCK_WAIT says), so that a record another
/// process is appending is not taken for a damaged one.
pub fn load_pipelines(
    stop_loading: &StopToken,
    filename: &Path,
    expected_cache_version: u32,
    load_compute: LoadCompute<'_>,
    load_graphics: LoadGraphics<'_>,
) {
    if !filename.exists() {
        return;
    }
    // Another emulator appending to the cache or rewriting it finishes first, so that what it is
    // writing is never taken for a damaged record.
    let lock = FileLock::new(
        &pipeline_cache_lock_path(filename),
        PIPELINE_CACHE_LOCK_WAIT,
        Some(stop_loading.flag()),
    );
    if stop_loading.stop_requested() {
        return;
    }
    if lock.held() {
        let _ = fs::remove_file(rewrite_path(filename)); // A rewrite cut off
    }
    let read = read_pipelines(
        stop_loading,
        filename,
        expected_cache_version,
        lock.held(),
        load_compute,
        load_graphics,
    );
    if let Err(error) = read {
        log_error!("{error}");
        if fs::remove_file(filename).is_err() {
            log_error!("Failed to delete pipeline cache file {}", filename.display());
        }
    }
}

/// The bytes serialize_pipeline appends for a record, for a shader cache v2 record. Empty when an
/// environment can't be serialized (see GenericEnvironment::can_be_serialized).
#[must_use]
pub fn serialize_pipeline_payload(
    key: &[u8],
    envs: &[&GenericEnvironment],
    read_properties: u32,
) -> Vec<u8> {
    if !envs.iter().all(|env| env.can_be_serialized()) {
        return Vec::new();
    }
    let mut bytes = (envs.len() as u32).to_le_bytes().to_vec();
    for env in envs {
        env.serialize(&mut bytes, read_properties).expect("writing to memory");
    }
    bytes.extend(key);
    bytes
}

/// Reads one record held in memory (serialize_pipeline_payload) as load_pipelines reads one in a
/// file: the callback reads the key. An error when the record is damaged or has bytes after its key.
pub fn read_pipeline_payload(
    payload: &[u8],
    load_compute: LoadCompute<'_>,
    load_graphics: LoadGraphics<'_>,
) -> io::Result<()> {
    let end = payload.len() as u64;
    let mut file = Cursor::new(payload);
    read_pipeline_environments(&mut file, end, load_compute, load_graphics)?;
    if file.position() != end {
        return Err(failure("Bytes after the key of a pipeline cache record"));
    }
    Ok(())
}

/// New code for the native program of an environment in a cache record (replace_pipeline_code)
#[derive(Clone, Debug)]
pub struct NativeCodeReplacement {
    pub code: Vec<u64>,
    /// The environment's texture bound buffer with this code
    pub texture_bound: u32,
}

/// Answers, for the shader hash (native_shader_hash) of a native environment's code and its texture
/// bound buffer, the code to replace it with, or nothing to keep it
pub type NativeCodeReplacer<'a> = &'a dyn Fn(u64, u32) -> Option<NativeCodeReplacement>;

#[derive(Clone, Debug, Default)]
pub struct ReplacedPipelineCode {
    pub payload: Vec<u8>,
    /// For each environment, the shader hash of its code before and after (equal when kept)
    pub shader_hashes: Vec<(u64, u64)>,
}

/// A record (serialize_pipeline_payload) with the code of its native environments replaced as
/// `replace` answers, and every other byte kept, the key included. An error when the record is
/// damaged, as from read_pipeline_payload.
pub fn replace_pipeline_code(
    payload: &[u8],
    replace: NativeCodeReplacer<'_>,
) -> io::Result<ReplacedPipelineCode> {
    // Where serialize writes the texture bound buffer, the read range and the code
    const TEXTURE_BOUND_OFFSET: usize = 6 * size_of::<u64>() + size_of::<u32>();
    const READ_HIGHEST_OFFSET: usize = TEXTURE_BOUND_OFFSET + 3 * size_of::<u32>();
    const CODE_OFFSET: usize = 6 * size_of::<u64>() + 7 * size_of::<u32>();
    let mut file = Cursor::new(payload);
    let num_envs = read_u32(&mut file)? as usize;
    if num_envs == 0 || num_envs > maxwell::MAX_SHADER_PROGRAM {
        return Err(failure("Invalid number of shader environments"));
    }
    let mut result = ReplacedPipelineCode::default();
    let mut copied = 0;
    for _ in 0..num_envs {
        let begin = file.position() as usize;
        let mut env = FileEnvironment::default();
        env.deserialize(&mut file, payload.len() as u64)?;
        let env_end = file.position() as usize;
        let hash = native_shader_hash(&env.code);
        let replacement = replace(hash, env.texture_bound).filter(|new| !new.code.is_empty());
        let Some(replacement) = replacement else {
            result.shader_hashes.push((hash, hash));
            continue;
        };
        result.payload.extend(&payload[copied..begin + CODE_OFFSET]);
        let header = result.payload.len() - CODE_OFFSET;
        let new_code = code_bytes(&replacement.code);
        let new_size = new_code.len() as u64;
        let mut store = |bytes: &[u8], offset: usize| {
            result.payload[offset..offset + bytes.len()].copy_from_slice(bytes);
        };
        store(&new_size.to_le_bytes(), header);
        store(&replacement.texture_bound.to_le_bytes(), header + TEXTURE_BOUND_OFFSET);
        let read_highest = env.read_lowest + (new_size as usize - INST_SIZE) as u32;
        store(&read_highest.to_le_bytes(), header + READ_HIGHEST_OFFSET);
        result.payload.extend(new_code);
        copied = begin + CODE_OFFSET + size_of_val(&env.code[..]);
        result.payload.extend(&payload[copied..env_end]);
        copied = env_end;
        result.shader_hashes.push((hash, native_shader_hash(&replacement.code)));
    }
    result.payload.extend(&payload[copied..]);
    Ok(result)
}

/// Reads the records of a cache file in order, up to the first damaged one, without its lock and
/// without ever changing or removing the file. False when it isn't a cache of this version.
pub fn read_pipelines_unchanged(
    filename: &Path,
    cache_version: u32,
    load_compute: LoadCompute<'_>,
    load_graphics: LoadGraphics<'_>,
) -> bool {
    let open = || -> io::Result<(BufReader<File>, u64, bool)> {
        let file = File::open(filename)?;
        let end = file.metadata()?.len();
        let mut file = BufReader::new(file);
        let magic_number: [u8; 8] = read_array(&mut file)?;
        let version = read_u32(&mut file)?;
        Ok((file, end, magic_number == MAGIC_NUMBER && version == cache_version))
    };
    let Ok((mut file, end, true)) = open() else {
        return false;
    };
    let mut read = || -> io::Result<()> {
        while file.stream_position()? != end {
            read_pipeline_environments(&mut file, end, load_compute, load_graphics)?;
        }
        Ok(())
    };
    if let Err(error) = read() {
        log_warning!(
            "Stopped reading pipeline cache file {} at a damaged record: {error}",
            filename.display()
        );
    }
    true
}

/// The record a load_pipelines callback has read: from `begin`, where its environment count is, to
/// where `file` is now, after its key.
pub fn read_pipeline_record(
    file: &mut dyn PipelineStream,
    begin: u64,
) -> io::Result<PipelineRecord> {
    let end = file.stream_position()?;
    let mut bytes = vec![0; (end - begin) as usize];
    file.seek(SeekFrom::Start(begin))?;
    file.read_exact(&mut bytes)?;
    Ok(PipelineRecord { begin, end, hash: city_hash64(&bytes), copy_of: 0 })
}

/// An error, as for a damaged record, unless a graphics record's key has as
/// many nonzero shader hashes as the record has environments: one is built from each.
pub fn check_graphics_record(unique_hashes: &[u64], num_envs: usize) -> io::Result<()> {
    if unique_hashes.iter().filter(|hash| **hash != 0).count() != num_envs {
        return Err(failure("Pipeline cache key and shader environments disagree"));
    }
    Ok(())
}

/// How many times a dispatch translates a refused compute program again. A retry with a usable
/// register either is accepted or is refused for a bank the register doesn't name, which stops the
/// retries, so the limit is only a safeguard.
pub const MAX_COMPUTE_HANDLE_BANK_RETRIES: u32 = 4;

/// The bound-buffer register value a check_compute_handle_banks refusal of `refused_bank` was made
/// with, when another value can change it: the bank is the environment's bound buffer and that
/// came from the launch's register. None when it came from a native program's lowering (which
/// names the bank in the instruction) or the bank is another descriptor's (a bindless handle's,
/// or a secondary handle's), which no register value changes.
#[must_use]
pub fn retryable_compute_handle_bank(env: &dyn Environment, refused_bank: u32) -> Option<u32> {
    // A native program's lowering replaces the register when the instruction names the bank, and a
    // recorded native environment doesn't say where its bound buffer came from.
    (refused_bank == env.texture_bound_buffer()
        && env.texture_bound_buffer_is_register().unwrap_or(false))
    .then_some(refused_bank)
}

/// Whether a compute program refused while the bound-buffer register was `refused_bound_buffer`
/// (retryable_compute_handle_bank) is translated again for a dispatch that sets `bound_buffer`: only
/// for another register that names one of compute's banks.
#[must_use]
pub fn retry_compute_handle_bank_refusal(
    refused_bound_buffer: u32,
    bound_buffer: u32,
    retries: u32,
) -> bool {
    bound_buffer != refused_bound_buffer
        && (bound_buffer as usize) < kepler_compute::NUM_CONST_BUFFERS
        && retries < MAX_COMPUTE_HANDLE_BANK_RETRIES
}

/// ComputeHandleBank when a compute program's texture or image descriptor reads its
/// handle from a constant buffer past the eight compute has (NUM_CONST_BUFFERS): the
/// pipeline reads the handle from that bank of the launch's eight at dispatch time.
pub fn check_compute_handle_banks(info: &Info) -> ShaderResult<()> {
    fn check<D: Descriptor>(descriptors: &[D]) -> ShaderResult<()> {
        for desc in descriptors {
            // A handle program reads its words through the bounded constant buffer addresses.
            if desc.handle_program() != !0 {
                continue;
            }
            let mut bank = desc.cbuf_index();
            if let Some((secondary, ..)) = desc.secondary() {
                bank = bank.max(secondary);
            }
            if bank as usize >= kepler_compute::NUM_CONST_BUFFERS {
                return Err(ShaderError::ComputeHandleBank(bank));
            }
        }
        Ok(())
    }
    check(&info.texture_buffer_descriptors)?;
    check(&info.image_buffer_descriptors)?;
    check(&info.texture_descriptors)?;
    check(&info.image_descriptors)
}

/// An error, as for a damaged record, unless a compute record's key has the
/// shared memory and workgroup sizes of its environment: both are read from the same launch.
pub fn check_compute_record(
    env: &FileEnvironment,
    shared_memory_size: u32,
    workgroup_size: &[u32; 3],
) -> io::Result<()> {
    if env.shared_memory_size() != shared_memory_size || env.workgroup_size() != *workgroup_size {
        return Err(failure("Pipeline cache key and shader environment disagree"));
    }
    Ok(())
}

fn read_range(source: &mut File, offset: u64, length: usize) -> io::Result<Vec<u8>> {
    let mut buffer = vec![0; length];
    source.seek(SeekFrom::Start(offset))?;
    source.read_exact(&mut buffer)?;
    Ok(buffer)
}

/// Whether the file still holds these records (sorted, apart) as the load read them, and each
/// copy's original
fn holds_records(source: &mut File, size: u64, records: &[PipelineRecord]) -> bool {
    let mut position = (MAGIC_NUMBER.len() + size_of::<u32>()) as u64;
    for record in records {
        if record.begin < position || record.end <= record.begin || record.end > size {
            return false;
        }
        position = record.end;
        let length = (record.end - record.begin) as usize;
        let Ok(bytes) = read_range(source, record.begin, length) else {
            return false;
        };
        if city_hash64(&bytes) != record.hash {
            return false;
        }
        if record.copy_of != 0
            && (record.copy_of > size - length as u64
                || !read_range(source, record.copy_of, length).is_ok_and(|copy| copy == bytes))
        {
            return false;
        }
    }
    true
}

/// Copies the file to `target` without these records (sorted, inside it), unless stopped
fn copy_without(
    source: &mut File,
    target: &mut File,
    size: u64,
    records: &[PipelineRecord],
    stop: &StopToken,
) -> io::Result<bool> {
    let mut buffer = vec![0; 1 << 20];
    let mut position = 0;
    source.rewind()?;
    let mut copy_until = |source: &mut File, position: &mut u64, until: u64| -> io::Result<bool> {
        while *position < until && !stop.stop_requested() {
            let count = (until - *position).min(buffer.len() as u64) as usize;
            source.read_exact(&mut buffer[..count])?;
            target.write_all(&buffer[..count])?;
            *position += count as u64;
        }
        Ok(*position == until)
    };
    for record in records {
        if !copy_until(source, &mut position, record.begin)? {
            return Ok(false);
        }
        source.seek(SeekFrom::Start(record.end))?;
        position = record.end;
    }
    copy_until(source, &mut position, size)
}

/// Rewrites a cache file without these records (complete records load_pipelines read from it when
/// it was `loaded_size` bytes long), keeping every other byte, records appended since included. The
/// new file is written beside the cache and renamed over it, so the cache is never left partly
/// written. All of it happens under the cache's lock, and only while the file still holds every
/// record as the load read it (and a copy's original); else, or when another process holds the
/// lock, it is stopped, or the last rewrite of this file failed and it hasn't
/// changed since, it returns false and leaves the file as it was.
///
/// C++ also asks the file system for its free space first. The standard library can't, so a full
/// disk fails the copy instead, as it does in C++ where the space can't be told.
pub fn remove_pipelines(
    stop: &StopToken,
    filename: &Path,
    cache_version: u32,
    loaded_size: u64,
    mut records: Vec<PipelineRecord>,
) -> bool {
    if records.is_empty() || stop.stop_requested() {
        return false;
    }
    records.sort_by_key(|record| record.begin);
    records.dedup();
    let name = filename.display();
    // Another emulator loading the cache, appending to it or rewriting it: a later boot does it.
    let lock = FileLock::new(&pipeline_cache_lock_path(filename), Duration::ZERO, None);
    if !lock.held() {
        log_info!("Not rewriting {name} now: it is in use or can't be locked");
        return false;
    }
    let opened = File::open(filename).and_then(|file| Ok((file.metadata()?.len(), file)));
    let Ok((size, mut source)) = opened else {
        return false;
    };
    let failed = failed_rewrite_path(filename);
    if fs::read(&failed).is_ok_and(|failed_size| failed_size == size.to_le_bytes()) {
        log_info!("Not rewriting {name} until it changes: it failed last time");
        return false;
    }
    let mut header = MAGIC_NUMBER.to_vec();
    header.extend(cache_version.to_le_bytes());
    if !read_range(&mut source, 0, header.len()).is_ok_and(|read| read == header)
        || size < loaded_size
        || !holds_records(&mut source, size, &records)
    {
        log_info!("Not rewriting {name}: it changed since it was read");
        return false;
    }
    let removed: u64 = records.iter().map(|record| record.end - record.begin).sum();
    let temporary = rewrite_path(filename);
    let mut rewrite = || -> io::Result<bool> {
        let mut target = File::create(&temporary)?;
        if !copy_without(&mut source, &mut target, size, &records, stop)? {
            return Ok(false);
        }
        // The rename can reach the disk before the data: commit the data first.
        target.sync_all()?;
        if stop.stop_requested() {
            return Ok(false);
        }
        fs::rename(&temporary, filename)?;
        Ok(true)
    };
    let result = rewrite();
    if matches!(result, Ok(true)) {
        let _ = fs::remove_file(&failed);
        log_info!(
            "Removed {} pipelines that cannot be chosen ({removed} bytes) from {name}",
            records.len()
        );
        return true;
    }
    let _ = fs::remove_file(&temporary);
    if !stop.stop_requested() {
        let error = result
            .err()
            .map_or_else(|| "the new file can't be written".to_owned(), |error| error.to_string());
        log_error!("Failed to rewrite {name}: {error}");
        // Not again at every boot: once the file has changed.
        let _ = fs::write(&failed, size.to_le_bytes());
    }
    false
}
