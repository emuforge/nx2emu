//! `video_core/shader_cache` (.h and.cpp) (upstream reference).
//!
//! The engines and graphics memory of `ChannelSetupCaches` are arguments. A program is held by an `Arc`, which takes the place
//! of `storage` and of the pointers into it, and an entry is named by its address in the lookup cache. Only the thread of the
//! graphics processor uses the cache, so its locks are gone; what the workers share is [`AsyncTranslationActivity`].
//!
//! Left out: `CaptureGraphicsPrograms` and `CaptureComputeProgram` (shader_cache.cpp:255-321, frame dumps),
//! `RefreshDebugRejections` (323-357, the debug server), the preflight of `NX2EMU_SHADER_DUMP` (468-497), what compute
//! programs of single games are replaced by (590-613), and `KnownComputeShader` with its checks (617-662, the split).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

pub mod bounded_store;
pub mod nx2_compute_writes;
pub mod shader_cache_v2;
pub mod shader_jobs;
pub mod shader_notify;
pub mod shader_stage_translation;
pub mod stage_cache;
pub mod transform_feedback;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};

use nx2_gpu::engines::kepler_compute::KeplerCompute;
use nx2_gpu::engines::maxwell_3d::Maxwell3D;
use nx2_gpu::engines::maxwell_3d::regs::{self as maxwell, ShaderType};

use crate::buffer_cache::device_memory_manager::{DeviceTracker, MaxwellDeviceMemoryManager};
use crate::buffer_cache::nx2_fast_draw::{self, Reason};
use crate::cache_types::{DAddr, DEVICE_PAGESIZE, GPUVAddr, VAddr};
use crate::dirty_flags;
use crate::page_filter::PageFilter;
use crate::shader_environment::capture::{LoweredNativeCode, verify_trap_guards};
use crate::shader_environment::cityhash::city_hash64;
use crate::shader_environment::gpu_memory::MemoryManager;
use crate::shader_environment::log::{log_error, log_info};
use crate::shader_environment::{
    ComputeEnvironment, GenericEnvironment, GraphicsEnvironment, ShaderError, ShaderResult,
    read_native_guard_constant,
};

const SHADER_PAGEBITS: u64 = 14;
const SHADER_PAGESIZE: u64 = 1 << SHADER_PAGEBITS;

pub const NUM_PROGRAMS: usize = 6;

const STAGE_ADDR_CACHE_SIZE: usize = 2048;

#[derive(Debug, Default)]
pub struct ShaderInfo {
    pub unique_hash: u64,
    pub size_bytes: usize,
    /// Lowered code of a native program, reused when its pipelines are built.
    pub lowered_native: Option<Arc<LoweredNativeCode>>,
}

struct Entry {
    addr_start: VAddr,
    addr_end: VAddr,
    data: Arc<ShaderInfo>,

    is_memory_marked: bool,
}

impl Entry {
    fn overlaps(&self, start: VAddr, end: VAddr) -> bool {
        start < self.addr_end && self.addr_start < end
    }
}

struct Rejection {
    error: ShaderError,
    first_page: VAddr,
    second_page: Option<VAddr>,
    gpu_addr: GPUVAddr,
    address_space: usize,
    map_serial: u64,
}

#[derive(Default)]
struct RejectionPage {
    refs: usize,
    cpu_watched: bool,
}

/// `GraphicsEnvironments`: one for each stage in use, in the order of the stages
#[derive(Default)]
pub struct GraphicsEnvironments {
    /// By program slot
    pub envs: [Option<Box<GraphicsEnvironment>>; NUM_PROGRAMS],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsyncRange {
    pub addr: VAddr,
    pub size: usize,
}

type CancelCallback = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct ActivityState {
    cancel_callback: Option<CancelCallback>,
    stop_requested: bool,
    invalidated: bool,
    cpu_done: bool,
}

/// Tracks guest device ranges accessed by an offloaded async translation CPU stage so
/// overlapping invalidations and unmaps wait for it (or cancel it if still queued) without
/// waiting on non-overlapping builds or Vulkan driver compiles.
pub struct AsyncTranslationActivity {
    pub tracked_ranges: Vec<AsyncRange>,
    pub unbounded_reads: bool,

    state: Mutex<ActivityState>,
    cv: Condvar,
}

impl AsyncTranslationActivity {
    fn state(&self) -> MutexGuard<'_, ActivityState> {
        self.state.lock().expect("an activity")
    }

    #[must_use]
    pub fn overlaps(&self, addr: VAddr, size: usize) -> bool {
        if self.unbounded_reads {
            return true;
        }
        if size == 0 {
            return false;
        }
        let end = addr.saturating_add(size as u64);
        self.tracked_ranges.iter().any(|range| {
            let range_end = range.addr.saturating_add(range.size as u64);
            range.size != 0 && addr < range_end && range.addr < end
        })
    }

    pub fn set_cancel_callback(&self, callback: CancelCallback) {
        let mut state = self.state();
        if state.cpu_done {
            return;
        }
        if state.stop_requested {
            drop(state);
            callback();
        } else {
            state.cancel_callback = Some(callback);
        }
    }

    pub fn clear_cancel_callback(&self) {
        // What the callback holds is dropped without the lock.
        let old_callback = self.state().cancel_callback.take();
        drop(old_callback);
    }

    pub fn mark_cpu_done(&self) {
        let old_callback = {
            let mut state = self.state();
            state.cpu_done = true;
            state.cancel_callback.take()
        };
        self.cv.notify_all();
        drop(old_callback);
    }

    #[must_use]
    pub fn is_cpu_done(&self) -> bool {
        self.state().cpu_done
    }

    #[must_use]
    pub fn is_invalidated(&self) -> bool {
        self.state().invalidated
    }
}

#[derive(Clone, Default)]
struct StageAddrEntry {
    gpu_addr: GPUVAddr,
    info: Option<Arc<ShaderInfo>>,
}

pub struct ShaderCache {
    /// Device pages this cache ever registered objects on (InnerInvalidation skips the rest).
    pub page_filter: PageFilter,

    pub shader_infos: [Option<Arc<ShaderInfo>>; NUM_PROGRAMS],
    pub last_shaders_valid: bool,

    /// The v2 cache that records the native programs lowered here, while one is open
    pub shader_cache_v2: Option<Arc<shader_cache_v2::Cache>>,

    device_memory: Arc<MaxwellDeviceMemoryManager>,

    lookup_cache: HashMap<VAddr, Entry>,
    compute_addrs: std::collections::HashSet<VAddr>,
    invalidation_cache: HashMap<u64, Vec<VAddr>>,
    marked_for_removal: Vec<VAddr>,

    rejected_native: HashMap<VAddr, Rejection>,
    rejected_page_refs: HashMap<VAddr, RejectionPage>,
    /// Bounds of the device pages watched so far, with an exclusive upper bound.
    rejected_lowest: VAddr,
    rejected_highest: VAddr,
    /// Removals of a shader or its rejection invalidate the last stage lookup.
    removal_serial: u64,
    seen_removal_serial: u64,
    seen_map_serial: u64,
    seen_remap_serial: u64,
    /// `seen_gpu_memory`, by its ID
    seen_gpu_memory: Option<usize>,

    stage_addr_cache: Box<[StageAddrEntry]>,

    async_translations: Vec<Arc<AsyncTranslationActivity>>,
}

impl Drop for ShaderCache {
    fn drop(&mut self) {
        self.clear_rejections();
    }
}

/// The address of the program in a slot, which the console's driver writes into reserved registers
fn program_address(regs: &maxwell::Regs, index: usize) -> GPUVAddr {
    let reserved = &regs.pipelines[index].reserved;
    u64::from(reserved[0] & 0xff) << 32 | u64::from(reserved[1])
}

const fn is_mesh_program(program: ShaderType) -> bool {
    matches!(program, ShaderType::VertexB | ShaderType::Tessellation)
}

impl ShaderCache {
    pub fn new(device_memory: Arc<MaxwellDeviceMemoryManager>) -> Self {
        Self {
            page_filter: PageFilter::new(),
            shader_infos: Default::default(),
            last_shaders_valid: false,
            shader_cache_v2: None,
            device_memory,
            lookup_cache: HashMap::new(),
            compute_addrs: std::collections::HashSet::new(),
            invalidation_cache: HashMap::new(),
            marked_for_removal: Vec::new(),
            rejected_native: HashMap::new(),
            rejected_page_refs: HashMap::new(),
            rejected_lowest: !0,
            rejected_highest: 0,
            removal_serial: 0,
            seen_removal_serial: 0,
            seen_map_serial: 0,
            seen_remap_serial: 0,
            seen_gpu_memory: None,
            stage_addr_cache: vec![StageAddrEntry::default(); STAGE_ADDR_CACHE_SIZE].into(),
            async_translations: Vec::new(),
        }
    }

    /// True when no shader register, mapping, or removal changed since the last valid refresh_stages.
    #[must_use]
    pub fn stages_clean(&self, maxwell3d: &Maxwell3D, gpu_memory: &MemoryManager<'_>) -> bool {
        !maxwell3d.dirty.flags.get(usize::from(dirty_flags::Shaders))
            && self.last_shaders_valid
            && self.removal_serial == self.seen_removal_serial
            && Some(gpu_memory.get_id()) == self.seen_gpu_memory
    }

    fn coalesce_ranges(ranges: &mut Vec<AsyncRange>) {
        ranges.retain(|range| range.size != 0);
        if ranges.len() <= 1 {
            return;
        }
        ranges.sort_by_key(|range| (range.addr, range.size));
        let mut write = 0;
        for read in 1..ranges.len() {
            let next = ranges[read];
            let back = &mut ranges[write];
            let back_end = back.addr.saturating_add(back.size as u64);
            if next.addr <= back_end {
                let next_end = next.addr.saturating_add(next.size as u64);
                if next_end > back_end {
                    back.size = (next_end - back.addr) as usize;
                }
            } else {
                write += 1;
                ranges[write] = next;
            }
        }
        ranges.truncate(write + 1);
    }

    pub fn register_async_translation(
        &mut self,
        mut tracked_ranges: Vec<AsyncRange>,
        unbounded_reads: bool,
    ) -> Arc<AsyncTranslationActivity> {
        Self::coalesce_ranges(&mut tracked_ranges);
        let activity = Arc::new(AsyncTranslationActivity {
            tracked_ranges,
            unbounded_reads,
            state: Mutex::default(),
            cv: Condvar::new(),
        });
        self.async_translations.retain(|existing| !existing.is_cpu_done());
        self.async_translations.push(Arc::clone(&activity));
        activity
    }

    pub fn wait_for_invalidated_async_translations(&mut self, ranges: &[(DAddr, usize)]) {
        self.async_translations.retain(|existing| !existing.is_cpu_done());
        let matches: Vec<_> = self
            .async_translations
            .iter()
            .filter(|activity| ranges.iter().any(|(addr, size)| activity.overlaps(*addr, *size)))
            .cloned()
            .collect();
        if matches.is_empty() {
            return;
        }
        for activity in &matches {
            let cancel = {
                let mut state = activity.state();
                state.invalidated = true;
                state.stop_requested = true;
                if state.cpu_done { None } else { state.cancel_callback.take() }
            };
            if let Some(cancel) = cancel {
                cancel();
            }
        }
        for activity in &matches {
            let state = activity.state();
            drop(activity.cv.wait_while(state, |state| !state.cpu_done).expect("an activity"));
        }
        self.async_translations.retain(|existing| !existing.is_cpu_done());
    }

    pub fn clear_async_translation_callbacks(&mut self) {
        self.async_translations.retain(|existing| !existing.is_cpu_done());
        for activity in &self.async_translations {
            activity.clear_cancel_callback();
        }
    }

    /// Removes shaders inside a given region
    pub fn invalidate_region(&mut self, addr: VAddr, size: usize) {
        self.wait_for_invalidated_async_translations(&[(addr, size)]);
        self.invalidate_pages_in_region(addr, size);
        self.remove_pending_shaders();
    }

    pub fn invalidate_regions(&mut self, sequences: &[(DAddr, usize)]) {
        if sequences.is_empty() {
            return;
        }
        self.wait_for_invalidated_async_translations(sequences);
        for (addr, size) in sequences {
            self.invalidate_pages_in_region(*addr, *size);
        }
        self.remove_pending_shaders();
    }

    /// Unmarks a memory region as cached and marks it for removal
    pub fn on_cache_invalidation(&mut self, addr: VAddr, size: usize) {
        self.wait_for_invalidated_async_translations(&[(addr, size)]);
        self.invalidate_pages_in_region(addr, size);
    }

    /// Flushes delayed removal operations
    pub fn sync_guest_host(&mut self) {
        self.remove_pending_shaders();
    }

    // Task and mesh programs are translated with the mesh registers and the header of the pass-through
    // geometry program (per-primitive outputs), so pipelines are keyed by them too.
    fn mesh_state_hash(maxwell3d: &Maxwell3D, gpu_memory: &MemoryManager<'_>) -> u64 {
        let regs = &maxwell3d.regs;
        let reg_array = regs.reg_array();
        let mut state = [0; 4 * (3 + 20)];
        let registers = [maxwell::MESH_SHADER_A, maxwell::MESH_SHADER_B, maxwell::MESH_INIT_SHADER];
        for (word, register) in state.as_chunks_mut::<4>().0.iter_mut().zip(registers) {
            *word = reg_array[register].to_le_bytes();
        }
        if regs.is_shader_config_enabled_type(ShaderType::Geometry) {
            let address = program_address(regs, ShaderType::Geometry.0 as usize);
            gpu_memory.read_block_unsafe(address, &mut state[12..]);
        }
        city_hash64(&state) | 1
    }

    /// Update the hashes and information of shader stages: true on success, false on error
    pub fn refresh_stages(
        &mut self,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &mut MemoryManager<'_>,
        unique_hashes: &mut [u64; NUM_PROGRAMS],
    ) -> bool {
        match self.refresh_stages_impl(maxwell3d, gpu_memory, unique_hashes) {
            Ok(valid) => valid,
            Err(error) => {
                self.last_shaders_valid = false;
                Self::log_rejected_stage(maxwell3d, gpu_memory, &error);
                false
            }
        }
    }

    fn refresh_stages_impl(
        &mut self,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &mut MemoryManager<'_>,
        unique_hashes: &mut [u64; NUM_PROGRAMS],
    ) -> ShaderResult<bool> {
        let shaders_dirty = usize::from(dirty_flags::Shaders);
        let removals = self.removal_serial;
        let map_serial = gpu_memory.host_pointer_serial();
        let remap_serial = gpu_memory.remap_host_serial();
        let memory_id = Some(gpu_memory.get_id());
        let cache_valid = removals == self.seen_removal_serial
            && remap_serial == self.seen_remap_serial
            && memory_id == self.seen_gpu_memory;
        if !maxwell3d.dirty.flags.get(shaders_dirty)
            && removals == self.seen_removal_serial
            && (self.last_shaders_valid || map_serial == self.seen_map_serial)
        {
            return Ok(self.last_shaders_valid);
        }
        if !cache_valid {
            self.stage_addr_cache.fill(StageAddrEntry::default());
        }
        self.seen_removal_serial = removals;
        self.seen_map_serial = map_serial;
        self.seen_remap_serial = remap_serial;
        self.seen_gpu_memory = memory_id;
        maxwell3d.dirty.flags.clear(shaders_dirty);

        let mesh = maxwell3d.regs.is_mesh_enabled();
        for index in 0..maxwell::MAX_SHADER_PROGRAM {
            let regs = &maxwell3d.regs;
            let program = ShaderType(index as u32);
            if !regs.is_shader_config_enabled(index)
                || (program == ShaderType::Pixel && regs.rasterize_enable == 0)
                // A header without code: the mesh program's environment reads its output map.
                || (mesh && program == ShaderType::Geometry)
            {
                unique_hashes[index] = 0;
                continue;
            }
            let shader_addr = program_address(regs, index);
            let cache_idx = ((shader_addr >> 6).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize;
            let cache_entry = &self.stage_addr_cache[cache_idx];
            let cached = cache_entry.info.as_ref().filter(|_| cache_entry.gpu_addr == shader_addr);
            let shader_info = match cached {
                Some(info) => Arc::clone(info),
                None => {
                    let Some(cpu_shader_addr) = gpu_memory.gpu_to_cpu_address(shader_addr) else {
                        log_error!("Invalid GPU address for shader {shader_addr:#016x}");
                        self.last_shaders_valid = false;
                        return Ok(false);
                    };
                    let info = match self.try_get(cpu_shader_addr) {
                        Some(info) => info,
                        None => {
                            let rejected = self.lookup_rejection(
                                gpu_memory,
                                cpu_shader_addr,
                                shader_addr,
                                self.seen_map_serial,
                            );
                            if rejected.is_some() {
                                // A rejected program skips draws without failing again.
                                self.last_shaders_valid = false;
                                return Ok(false);
                            }
                            self.make_graphics_info(
                                maxwell3d,
                                gpu_memory,
                                program,
                                shader_addr,
                                cpu_shader_addr,
                            )?
                        }
                    };
                    self.stage_addr_cache[cache_idx] =
                        StageAddrEntry { gpu_addr: shader_addr, info: Some(Arc::clone(&info)) };
                    info
                }
            };
            unique_hashes[index] = shader_info.unique_hash;
            if mesh && is_mesh_program(program) {
                unique_hashes[index] ^= Self::mesh_state_hash(maxwell3d, gpu_memory);
            }
            self.shader_infos[index] = Some(shader_info);
        }
        self.last_shaders_valid = true;
        Ok(true)
    }

    /// Native programs are lowered while the environment is built (once: the ShaderInfo keeps the
    /// result for the pipeline's environments).
    fn make_graphics_info(
        &mut self,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &mut MemoryManager<'_>,
        program: ShaderType,
        shader_addr: GPUVAddr,
        cpu_shader_addr: VAddr,
    ) -> ShaderResult<Arc<ShaderInfo>> {
        let cache_v2 = self.shader_cache_v2.clone();
        let made = GraphicsEnvironment::new(
            maxwell3d,
            gpu_memory,
            program,
            shader_addr,
            0,
            None,
            cache_v2.as_deref(),
        );
        match made {
            Ok(mut env) => Ok(self.make_shader_info(&mut env.generic, cpu_shader_addr)),
            Err(error) => {
                self.remember_rejection(
                    gpu_memory,
                    cpu_shader_addr,
                    shader_addr,
                    self.seen_map_serial,
                    &error,
                );
                // Once per program: which stage slot it is bound to, its header and the slot's
                // registers (to tell how a pipeline with task/mesh programs is set up).
                static DESCRIBED: LazyLock<Mutex<HashSet<GPUVAddr>>> =
                    LazyLock::new(Mutex::default);
                if DESCRIBED.lock().expect("a list of programs").insert(shader_addr) {
                    let mut header = [0; 20];
                    gpu_memory.read_block_unsafe(shader_addr, &mut header);
                    let words = header.as_chunks::<4>().0.iter();
                    let header: Vec<_> =
                        words.map(|word| format!("{:08x}", u32::from_le_bytes(*word))).collect();
                    log_error!(
                        "Rejected program {shader_addr:#x} is bound to stage {}: header {}, \
                         slot {:x?}",
                        program.0,
                        header.join(" "),
                        maxwell3d.regs.pipelines[program.0 as usize]
                    );
                }
                Err(error)
            }
        }
    }

    fn log_rejected_stage(
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager<'_>,
        error: &ShaderError,
    ) {
        // Each rejected program is logged once (the draws that use it keep failing quietly).
        static LOGGED: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Mutex::default);
        let what = error.to_string();
        if LOGGED.lock().expect("a list of errors").insert(what.clone()) {
            log_error!("Native graphics shader rejected: {what}");
        }
        // Once: show what the vertex stage has bound, to find where an unbound bank's data lives.
        static DUMPED_ERRORS: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let mut dumped = DUMPED_ERRORS.lock().expect("a list of errors");
        if what.contains("constant buffer")
            && dumped.len() < 12
            && dumped.iter().filter(|other| **other == what).count() < 3
        {
            log_info!("VS cbuf dump for: {}", what.chars().take(40).collect::<String>());
            dumped.push(what);
            for slot in 3..8 {
                let buffer = &maxwell3d.state.shader_stages[0].const_buffers[slot];
                if !buffer.enabled {
                    continue;
                }
                let mut words = [0; 24 * 4];
                gpu_memory.read_block_unsafe(buffer.address, &mut words);
                let words = words.as_chunks::<4>().0.iter();
                let words: Vec<_> =
                    words.map(|word| format!("{:08x}", u32::from_le_bytes(*word))).collect();
                log_info!(
                    "VS cbuf {slot} at {:#x} size {:#x}: {}",
                    buffer.address,
                    buffer.size,
                    words.join(" ")
                );
            }
        }
    }

    /// Returns information about the current compute shader, none when it can't run
    pub fn compute_shader(
        &mut self,
        kepler_compute: &mut KeplerCompute,
        gpu_memory: &mut MemoryManager<'_>,
    ) -> ShaderResult<Option<Arc<ShaderInfo>>> {
        let program_base = kepler_compute.regs.code_loc.address();
        let program_start = kepler_compute.launch_description.program_start();
        let shader_addr = program_base + u64::from(program_start);
        let Some(cpu_shader_addr) = gpu_memory.gpu_to_cpu_address(shader_addr) else {
            log_error!("Invalid GPU address for shader {shader_addr:#016x}");
            return Ok(None);
        };
        if let Some(shader) = self.try_get(cpu_shader_addr) {
            self.compute_addrs.insert(cpu_shader_addr);
            if let Some(lowered) = &shader.lowered_native
                && !verify_trap_guards(&lowered.trap_prefix, &mut |bank, offset| {
                    read_native_guard_constant(kepler_compute, gpu_memory, bank, offset)
                })
            {
                return Err(ShaderError::TrapGuard);
            }
            return Ok(Some(shader));
        }
        let map_serial = gpu_memory.host_pointer_serial();
        if self.lookup_rejection(gpu_memory, cpu_shader_addr, shader_addr, map_serial).is_some() {
            return Ok(None);
        }
        let cache_v2 = self.shader_cache_v2.clone();
        // The program lies at its own address here, where the upstream reference gives the base and an offset
        // that its native environment then sets to zero.
        let made = ComputeEnvironment::new(
            kepler_compute,
            gpu_memory,
            shader_addr,
            0,
            None,
            cache_v2.as_deref(),
        );
        match made {
            Ok(mut env) => {
                self.compute_addrs.insert(cpu_shader_addr);
                Ok(Some(self.make_shader_info(&mut env.generic, cpu_shader_addr)))
            }
            // Constants can become valid on the next dispatch; do not cache this rejection.
            Err(ShaderError::TrapGuard) => Err(ShaderError::TrapGuard),
            Err(error) => {
                self.remember_rejection(
                    gpu_memory,
                    cpu_shader_addr,
                    shader_addr,
                    map_serial,
                    &error,
                );
                Err(error)
            }
        }
    }

    fn lookup_rejection(
        &mut self,
        gpu_memory: &MemoryManager<'_>,
        addr: VAddr,
        gpu_addr: GPUVAddr,
        map_serial: u64,
    ) -> Option<ShaderError> {
        let rejection = self.rejected_native.get(&addr)?;
        if rejection.gpu_addr == gpu_addr
            && rejection.address_space == gpu_memory.get_id()
            && rejection.map_serial == map_serial
        {
            return Some(rejection.error.clone());
        }
        let rejection = self.rejected_native.remove(&addr).expect("found above");
        self.unwatch_rejection(&rejection);
        self.removal_serial += 1;
        None
    }

    fn remember_rejection(
        &mut self,
        gpu_memory: &MemoryManager<'_>,
        addr: VAddr,
        gpu_addr: GPUVAddr,
        map_serial: u64,
        error: &ShaderError,
    ) {
        const PAGE_MASK: u64 = DEVICE_PAGESIZE - 1;
        const WATCH_BYTES: u64 = 0x100;
        if self.rejected_native.contains_key(&addr) {
            return;
        }
        let first_page = addr & !PAGE_MASK;
        let mut second_page = None;
        if (gpu_addr & PAGE_MASK) + WATCH_BYTES > DEVICE_PAGESIZE {
            second_page = gpu_memory
                .gpu_to_cpu_address((gpu_addr | PAGE_MASK) + 1)
                .filter(|page| *page != first_page);
        }
        for page in std::iter::once(first_page).chain(second_page) {
            self.watch_rejected_page(page);
        }
        let rejection = Rejection {
            error: error.clone(),
            first_page,
            second_page,
            gpu_addr,
            address_space: gpu_memory.get_id(),
            map_serial,
        };
        self.rejected_native.insert(addr, rejection);
    }

    fn watch_rejected_page(&mut self, page: VAddr) {
        let known = self.rejected_page_refs.contains_key(&page);
        let watched = self.rejected_page_refs.entry(page).or_default();
        watched.refs += 1;
        if !known {
            self.page_filter.mark(page, DEVICE_PAGESIZE);
            self.rejected_lowest = self.rejected_lowest.min(page);
            self.rejected_highest = self.rejected_highest.max(page + DEVICE_PAGESIZE);
        }
        let has_memory = self.device_memory.get_pointer(page).is_some();
        if !watched.cpu_watched && has_memory {
            self.device_memory.update_pages_cached_count(page, DEVICE_PAGESIZE as usize, 1);
            watched.cpu_watched = true;
        }
    }

    fn unwatch_rejection(&mut self, rejection: &Rejection) {
        for page in std::iter::once(rejection.first_page).chain(rejection.second_page) {
            let watched = self.rejected_page_refs.get_mut(&page).expect("a watched page");
            watched.refs -= 1;
            if watched.refs == 0 {
                if watched.cpu_watched {
                    self.device_memory.update_pages_cached_count(
                        page,
                        DEVICE_PAGESIZE as usize,
                        -1,
                    );
                }
                self.rejected_page_refs.remove(&page);
            }
        }
    }

    fn clear_rejections(&mut self) {
        if self.rejected_native.is_empty() {
            return;
        }
        for rejection in std::mem::take(&mut self.rejected_native).into_values() {
            self.unwatch_rejection(&rejection);
        }
        self.removal_serial += 1;
    }

    /// Collect the current graphics environments
    pub fn get_graphics_environments(
        &self,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &mut MemoryManager<'_>,
        unique_hashes: &[u64; NUM_PROGRAMS],
    ) -> ShaderResult<GraphicsEnvironments> {
        let mut result = GraphicsEnvironments::default();
        for index in 0..NUM_PROGRAMS {
            if unique_hashes[index] == 0 {
                continue;
            }
            let info = self.shader_infos[index].as_ref().expect("RefreshStages set it");
            let address = program_address(&maxwell3d.regs, index);
            let mut env = GraphicsEnvironment::new(
                maxwell3d,
                gpu_memory,
                ShaderType(index as u32),
                address,
                0,
                info.lowered_native.clone(),
                None,
            )?;
            env.generic.set_cached_size(info.size_bytes)?;
            result.envs[index] = Some(Box::new(env));
        }
        Ok(result)
    }

    /// Tries to obtain a cached shader starting in a given address
    fn try_get(&self, addr: VAddr) -> Option<Arc<ShaderInfo>> {
        self.lookup_cache.get(&addr).map(|entry| Arc::clone(&entry.data))
    }

    /// Register in the cache a given entry
    fn register(&mut self, data: Arc<ShaderInfo>, addr: VAddr, size: usize) {
        let addr_end = addr + size as u64;
        let entry = Entry { addr_start: addr, addr_end, data, is_memory_marked: true };
        self.lookup_cache.entry(addr).or_insert(entry);
        self.page_filter.mark(addr, size as u64);

        let page_end = (addr_end + SHADER_PAGESIZE - 1) >> SHADER_PAGEBITS;
        for page in addr >> SHADER_PAGEBITS..page_end {
            self.invalidation_cache.entry(page).or_default().push(addr);
        }

        self.device_memory.update_pages_cached_count(addr, size, 1);
    }

    /// Invalidate pages in a given region
    fn invalidate_pages_in_region(&mut self, addr: VAddr, size: usize) {
        if size == 0 {
            return;
        }
        let addr_end = addr + size as u64;
        // Rejected programs are few and in a few places: look at them only for writes that can
        // reach them (this runs for every inline upload and pre-draw invalidation).
        if addr_end > self.rejected_lowest && addr < self.rejected_highest {
            let overlaps = |page: VAddr| page < addr_end && addr < page + DEVICE_PAGESIZE;
            let removed: Vec<_> = self
                .rejected_native
                .extract_if(|_, rejection| {
                    overlaps(rejection.first_page) || rejection.second_page.is_some_and(overlaps)
                })
                .collect();
            for (_, rejection) in &removed {
                self.unwatch_rejection(rejection);
            }
            if !removed.is_empty() {
                self.removal_serial += 1;
            }
        }
        let page_end = (addr_end + SHADER_PAGESIZE - 1) >> SHADER_PAGEBITS;
        for page in addr >> SHADER_PAGEBITS..page_end {
            if self.invalidation_cache.contains_key(&page) {
                self.invalidate_page_entries(page, addr, addr_end);
            }
        }
    }

    /// Remove shaders marked for deletion
    fn remove_pending_shaders(&mut self) {
        if self.marked_for_removal.is_empty() {
            return;
        }
        // Remove duplicates
        self.marked_for_removal.sort_unstable();
        self.marked_for_removal.dedup();
        let mut removed_compute = false;
        for addr in std::mem::take(&mut self.marked_for_removal) {
            if self.compute_addrs.remove(&addr) {
                removed_compute = true;
            }
            self.lookup_cache.remove(&addr).expect("a marked shader is in the cache");
        }
        if removed_compute {
            nx2_compute_writes::invalidate_all();
        }
        nx2_fast_draw::break_(Reason::Invalidation, 0);
        self.removal_serial += 1;
    }

    /// Invalidates entries in a given range for the passed page
    fn invalidate_page_entries(&mut self, page: u64, addr: VAddr, addr_end: VAddr) {
        let mut index = 0;
        while let Some(&entry) = self.invalidation_cache[&page].get(index) {
            if !self.lookup_cache[&entry].overlaps(addr, addr_end) {
                index += 1;
                continue;
            }
            self.unmark_memory(entry);
            self.remove_entry_from_invalidation_cache(entry);
            self.marked_for_removal.push(entry);
        }
    }

    /// Removes all references to an entry in the invalidation cache
    fn remove_entry_from_invalidation_cache(&mut self, entry: VAddr) {
        let addr_end = self.lookup_cache[&entry].addr_end;
        let page_end = (addr_end + SHADER_PAGESIZE - 1) >> SHADER_PAGEBITS;
        for page in entry >> SHADER_PAGEBITS..page_end {
            let entries = self.invalidation_cache.get_mut(&page).expect("a registered page");
            let at = entries.iter().position(|other| *other == entry).expect("a registered entry");
            entries.remove(at);
        }
    }

    /// Unmarks an entry from the rasterizer cache
    fn unmark_memory(&mut self, entry: VAddr) {
        let entry = self.lookup_cache.get_mut(&entry).expect("a registered entry");
        if !entry.is_memory_marked {
            return;
        }
        entry.is_memory_marked = false;
        let size = (entry.addr_end - entry.addr_start) as usize;
        self.device_memory.update_pages_cached_count(entry.addr_start, size, -1);
    }

    /// Create a new shader entry and register it
    fn make_shader_info(
        &mut self,
        env: &mut GenericEnvironment,
        cpu_addr: VAddr,
    ) -> Arc<ShaderInfo> {
        // Every program is native, so its hash and size are known without a control flow graph.
        let info = Arc::new(ShaderInfo {
            unique_hash: env.analyze().expect("the hash of a native program"),
            size_bytes: env.cached_size_bytes(),
            lowered_native: env.lowered_native().cloned(),
        });
        if let (Some(record), Some(cache)) = (env.take_program_record(), &self.shader_cache_v2) {
            cache.record_program(&record);
        }
        let size_bytes = match env.source_size_bytes() {
            0 => info.size_bytes,
            source => source,
        };
        self.register(Arc::clone(&info), cpu_addr, size_bytes);
        info
    }
}
