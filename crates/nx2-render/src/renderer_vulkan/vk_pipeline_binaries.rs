//! `video_core/renderer_vulkan/vk_pipeline_binaries` (.h and.cpp) (upstream reference), without the counts for its stutter trace
//! (vk_pipeline_binaries.cpp:271, 277, 303).
//!
//! `ash` 0.38 lacks VK_KHR_pipeline_binary, so [`khr`] has what is used of it, as the Vulkan headers do.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::ffi::{CStr, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ash::vk::{self, Handle as _};

use crate::shader_cache::shader_cache_v2::cache::DRIVER_FILE_NAME;
use crate::shader_cache::shader_cache_v2::cache_format::RecordKind;
use crate::shader_cache::shader_cache_v2::driver_blobs::{
    self, DeviceIdentity, DriverBlobCounts, DriverBlobDiscard, DriverBlobOptions, DriverBlobStore,
    MAX_PIPELINE_BINARIES, decode_binaries, encode_binaries,
};
use crate::shader_environment::log::{log_info, log_warning};
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_wrapper::{self as vkw, DeviceDispatch, VkResult};

/// VK_KHR_pipeline_binary
mod khr {
    use std::ffi::c_void;

    use ash::vk;

    pub const PIPELINE_BINARY_CREATE_INFO: vk::StructureType =
        vk::StructureType::from_raw(1_000_483_001);
    pub const PIPELINE_BINARY_INFO: vk::StructureType = vk::StructureType::from_raw(1_000_483_002);
    pub const PIPELINE_BINARY_KEY: vk::StructureType = vk::StructureType::from_raw(1_000_483_003);
    pub const RELEASE_CAPTURED_PIPELINE_DATA_INFO: vk::StructureType =
        vk::StructureType::from_raw(1_000_483_005);
    pub const PIPELINE_BINARY_DATA_INFO: vk::StructureType =
        vk::StructureType::from_raw(1_000_483_006);
    pub const PIPELINE_CREATE_INFO: vk::StructureType = vk::StructureType::from_raw(1_000_483_007);
    pub const PIPELINE_BINARY_HANDLES_INFO: vk::StructureType =
        vk::StructureType::from_raw(1_000_483_009);

    pub const MAX_PIPELINE_BINARY_KEY_SIZE: usize = 32;
    /// VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR
    pub const PIPELINE_CREATE_2_CAPTURE_DATA: u64 = 0x8000_0000;

    /// `VkPipelineBinaryKHR`
    pub type PipelineBinary = u64;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct PipelineBinaryKey {
        pub s_type: vk::StructureType,
        pub p_next: *mut c_void,
        pub key_size: u32,
        pub key: [u8; MAX_PIPELINE_BINARY_KEY_SIZE],
    }
    impl Default for PipelineBinaryKey {
        fn default() -> Self {
            Self {
                s_type: PIPELINE_BINARY_KEY,
                p_next: std::ptr::null_mut(),
                key_size: 0,
                key: [0; MAX_PIPELINE_BINARY_KEY_SIZE],
            }
        }
    }

    #[repr(C)]
    pub struct PipelineBinaryData {
        pub data_size: usize,
        pub p_data: *mut c_void,
    }

    #[repr(C)]
    pub struct PipelineBinaryKeysAndData {
        pub binary_count: u32,
        pub p_pipeline_binary_keys: *const PipelineBinaryKey,
        pub p_pipeline_binary_data: *const PipelineBinaryData,
    }

    /// `VkPipelineCreateInfoKHR`
    #[repr(C)]
    pub struct PipelineCreateInfo {
        pub s_type: vk::StructureType,
        pub p_next: *mut c_void,
    }

    #[repr(C)]
    pub struct PipelineBinaryCreateInfo {
        pub s_type: vk::StructureType,
        pub p_next: *const c_void,
        pub p_keys_and_data_info: *const PipelineBinaryKeysAndData,
        pub pipeline: vk::Pipeline,
        pub p_pipeline_create_info: *const PipelineCreateInfo,
    }

    #[repr(C)]
    pub struct PipelineBinaryInfo {
        pub s_type: vk::StructureType,
        pub p_next: *const c_void,
        pub binary_count: u32,
        pub p_pipeline_binaries: *const PipelineBinary,
    }

    #[repr(C)]
    pub struct ReleaseCapturedPipelineDataInfo {
        pub s_type: vk::StructureType,
        pub p_next: *mut c_void,
        pub pipeline: vk::Pipeline,
    }

    #[repr(C)]
    pub struct PipelineBinaryDataInfo {
        pub s_type: vk::StructureType,
        pub p_next: *mut c_void,
        pub pipeline_binary: PipelineBinary,
    }

    #[repr(C)]
    pub struct PipelineBinaryHandlesInfo {
        pub s_type: vk::StructureType,
        pub p_next: *const c_void,
        pub pipeline_binary_count: u32,
        pub p_pipeline_binaries: *mut PipelineBinary,
    }

    type Allocator<'a> = *const vk::AllocationCallbacks<'a>;
    pub type CreatePipelineBinaries = unsafe extern "system" fn(
        vk::Device,
        *const PipelineBinaryCreateInfo,
        Allocator<'_>,
        *mut PipelineBinaryHandlesInfo,
    ) -> vk::Result;
    pub type DestroyPipelineBinary =
        unsafe extern "system" fn(vk::Device, PipelineBinary, Allocator<'_>);
    pub type GetPipelineKey = unsafe extern "system" fn(
        vk::Device,
        *const PipelineCreateInfo,
        *mut PipelineBinaryKey,
    ) -> vk::Result;
    pub type GetPipelineBinaryData = unsafe extern "system" fn(
        vk::Device,
        *const PipelineBinaryDataInfo,
        *mut PipelineBinaryKey,
        *mut usize,
        *mut c_void,
    ) -> vk::Result;
    pub type ReleaseCapturedPipelineData = unsafe extern "system" fn(
        vk::Device,
        *const ReleaseCapturedPipelineDataInfo,
        Allocator<'_>,
    ) -> vk::Result;
}

/// The extension's functions, which the device's dispatch table does not have
#[derive(Clone, Copy)]
struct BinaryDispatch {
    device: vk::Device,
    get_pipeline_key: khr::GetPipelineKey,
    create_pipeline_binaries: khr::CreatePipelineBinaries,
    destroy_pipeline_binary: khr::DestroyPipelineBinary,
    get_pipeline_binary_data: khr::GetPipelineBinaryData,
    release_captured_pipeline_data: khr::ReleaseCapturedPipelineData,
}

impl BinaryDispatch {
    fn load(dld: &DeviceDispatch) -> Option<Self> {
        let device = dld.device.handle();
        let load = |name: &CStr| {
            // SAFETY: the device is alive and the name ends in a zero.
            unsafe { dld.instance.instance.get_device_proc_addr(device, name.as_ptr()) }
        };
        // SAFETY: each function has the type that the Vulkan headers give to its name.
        unsafe {
            Some(Self {
                device,
                get_pipeline_key: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    khr::GetPipelineKey,
                >(load(c"vkGetPipelineKeyKHR")?),
                create_pipeline_binaries: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    khr::CreatePipelineBinaries,
                >(load(c"vkCreatePipelineBinariesKHR")?),
                destroy_pipeline_binary: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    khr::DestroyPipelineBinary,
                >(load(c"vkDestroyPipelineBinaryKHR")?),
                get_pipeline_binary_data: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    khr::GetPipelineBinaryData,
                >(load(c"vkGetPipelineBinaryDataKHR")?),
                release_captured_pipeline_data: std::mem::transmute::<
                    unsafe extern "system" fn(),
                    khr::ReleaseCapturedPipelineData,
                >(load(
                    c"vkReleaseCapturedPipelineDataKHR",
                )?),
            })
        }
    }

    fn destroy_binaries(&self, binaries: &[khr::PipelineBinary]) {
        for &binary in binaries {
            if binary != 0 {
                // SAFETY: the binary was made with this device and nothing uses it any more.
                unsafe { (self.destroy_pipeline_binary)(self.device, binary, std::ptr::null()) };
            }
        }
    }
}

/// `VkGraphicsPipelineCreateInfo` or `VkComputePipelineCreateInfo`
trait CreateInfo: Copy {
    fn flags(&self) -> vk::PipelineCreateFlags;
    fn next(&self) -> *const c_void;
    fn set_next(&mut self, next: *const c_void);
    /// # Safety
    /// What the info points to is alive.
    unsafe fn create_raw(
        &self,
        dld: &DeviceDispatch,
        cache: vk::PipelineCache,
        pipeline: &mut vk::Pipeline,
    ) -> vk::Result;
    fn create_normally(
        &self,
        logical: &vkw::Device,
        cache: vk::PipelineCache,
    ) -> VkResult<vkw::Pipeline>;
}

macro_rules! create_info {
    ($info:ty, $raw:ident, $normal:ident) => {
        impl CreateInfo for $info {
            fn flags(&self) -> vk::PipelineCreateFlags {
                self.flags
            }
            fn next(&self) -> *const c_void {
                self.p_next
            }
            fn set_next(&mut self, next: *const c_void) {
                self.p_next = next;
            }
            unsafe fn create_raw(
                &self,
                dld: &DeviceDispatch,
                cache: vk::PipelineCache,
                pipeline: &mut vk::Pipeline,
            ) -> vk::Result {
                // SAFETY: the caller promises that the info is valid.
                unsafe {
                    (dld.device.fp_v1_0().$raw)(
                        dld.device.handle(),
                        cache,
                        1,
                        self,
                        std::ptr::null(),
                        pipeline,
                    )
                }
            }
            fn create_normally(
                &self,
                logical: &vkw::Device,
                cache: vk::PipelineCache,
            ) -> VkResult<vkw::Pipeline> {
                logical.$normal(self, cache)
            }
        }
    };
}
create_info!(
    vk::GraphicsPipelineCreateInfo<'_>,
    create_graphics_pipelines,
    create_graphics_pipeline
);
create_info!(vk::ComputePipelineCreateInfo<'_>, create_compute_pipelines, create_compute_pipeline);

/// # Safety
/// The chain is alive.
unsafe fn has_next(next: *const c_void, type_: vk::StructureType) -> bool {
    let mut item = next.cast::<vk::BaseInStructure<'_>>();
    // SAFETY: the caller promises that the chain is alive.
    while let Some(structure) = unsafe { item.as_ref() } {
        if structure.s_type == type_ {
            return true;
        }
        item = structure.p_next;
    }
    false
}

/// AMD's proprietary driver keeps no graphics pipeline with dynamic vertex input in its own disk
/// cache, so where the store runs there it is all there is: a shader precache stores every cached
/// pipeline (~600 MB for a game with ~17,000) and the default 384 MiB compaction dropped a third
/// of it. AMD compacts past 1 GiB, and never drops what a session used or wrote below 4 GiB.
fn blob_options(device: &Device) -> DriverBlobOptions {
    let mut options = DriverBlobOptions::default();
    if device.get_driver_id() == vk::DriverId::AMD_PROPRIETARY {
        options.max_bytes = 1 << 30;
        options.target_bytes = options.max_bytes / 8 * 7;
        options.session_cap_bytes = 4 << 30;
        options.ceiling_bytes = options.session_cap_bytes;
    }
    options
}

/// Libraries, and create infos that already chain binaries or flags of their own, are left alone.
///
/// # Safety
/// What the info points to is alive.
unsafe fn takes_binaries(ci: &impl CreateInfo) -> bool {
    !ci.flags().contains(vk::PipelineCreateFlags::LIBRARY_KHR)
        && [
            vk::StructureType::PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
            khr::PIPELINE_BINARY_INFO,
            vk::StructureType::PIPELINE_LIBRARY_CREATE_INFO_KHR,
            vk::StructureType::GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
        ]
        .into_iter()
        // SAFETY: the caller promises that the chain is alive.
        .all(|type_| !unsafe { has_next(ci.next(), type_) })
}

fn key_bytes(key: &khr::PipelineBinaryKey) -> Option<Vec<u8>> {
    let size = key.key_size as usize;
    if size == 0 || size > khr::MAX_PIPELINE_BINARY_KEY_SIZE {
        return None;
    }
    Some(key.key[..size].to_vec())
}

/// The pipeline built from stored binaries, or null when the driver refuses them
///
/// # Safety
/// What the info points to is alive.
unsafe fn create_from_binaries(
    dld: &DeviceDispatch,
    binary_dld: &BinaryDispatch,
    stored: &driver_blobs::PipelineBinaries,
    ci: &impl CreateInfo,
) -> vk::Pipeline {
    let count = stored.binaries.len();
    let mut keys = vec![khr::PipelineBinaryKey::default(); count];
    let mut data = Vec::with_capacity(count);
    for (key, binary) in keys.iter_mut().zip(&stored.binaries) {
        key.key_size = binary.key.len() as u32;
        key.key[..binary.key.len()].copy_from_slice(&binary.key);
        data.push(khr::PipelineBinaryData {
            data_size: binary.data.len(),
            p_data: binary.data.as_ptr().cast_mut().cast(),
        });
    }
    let keys_and_data = khr::PipelineBinaryKeysAndData {
        binary_count: count as u32,
        p_pipeline_binary_keys: keys.as_ptr(),
        p_pipeline_binary_data: data.as_ptr(),
    };
    let binary_ci = khr::PipelineBinaryCreateInfo {
        s_type: khr::PIPELINE_BINARY_CREATE_INFO,
        p_next: std::ptr::null(),
        p_keys_and_data_info: &raw const keys_and_data,
        pipeline: vk::Pipeline::null(),
        p_pipeline_create_info: std::ptr::null(),
    };
    let mut binaries = vec![0; count];
    let mut handles = khr::PipelineBinaryHandlesInfo {
        s_type: khr::PIPELINE_BINARY_HANDLES_INFO,
        p_next: std::ptr::null(),
        pipeline_binary_count: count as u32,
        p_pipeline_binaries: binaries.as_mut_ptr(),
    };
    let mut pipeline = vk::Pipeline::null();
    // SAFETY: all that the infos name lives through the call, and `handles` has room for each binary.
    let created = unsafe {
        (binary_dld.create_pipeline_binaries)(
            binary_dld.device,
            &raw const binary_ci,
            std::ptr::null(),
            &raw mut handles,
        )
    };
    if created == vk::Result::SUCCESS {
        let binary_info = khr::PipelineBinaryInfo {
            s_type: khr::PIPELINE_BINARY_INFO,
            p_next: ci.next(),
            binary_count: count as u32,
            p_pipeline_binaries: binaries.as_ptr(),
        };
        let mut from_binaries = *ci;
        from_binaries.set_next((&raw const binary_info).cast());
        // A pipeline built from binaries takes no pipeline cache.
        // SAFETY: the caller promises a valid info, and the chained one is alive.
        let result =
            unsafe { from_binaries.create_raw(dld, vk::PipelineCache::null(), &mut pipeline) };
        if result != vk::Result::SUCCESS {
            pipeline = vk::Pipeline::null();
        }
    }
    binary_dld.destroy_binaries(&binaries);
    pipeline
}

/// The binaries of a pipeline compiled with VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR
fn capture(
    binary_dld: &BinaryDispatch,
    pipeline: vk::Pipeline,
) -> Option<driver_blobs::PipelineBinaries> {
    let device = binary_dld.device;
    let binary_ci = khr::PipelineBinaryCreateInfo {
        s_type: khr::PIPELINE_BINARY_CREATE_INFO,
        p_next: std::ptr::null(),
        p_keys_and_data_info: std::ptr::null(),
        pipeline,
        p_pipeline_create_info: std::ptr::null(),
    };
    let mut handles = khr::PipelineBinaryHandlesInfo {
        s_type: khr::PIPELINE_BINARY_HANDLES_INFO,
        p_next: std::ptr::null(),
        pipeline_binary_count: 0,
        p_pipeline_binaries: std::ptr::null_mut(),
    };
    let create = |handles: &mut khr::PipelineBinaryHandlesInfo| {
        // SAFETY: the pipeline was made to be captured, and `handles` has room for the binaries it counts, or no pointer.
        unsafe {
            (binary_dld.create_pipeline_binaries)(
                device,
                &raw const binary_ci,
                std::ptr::null(),
                handles,
            )
        }
    };
    if create(&mut handles) != vk::Result::SUCCESS
        || handles.pipeline_binary_count == 0
        || handles.pipeline_binary_count > MAX_PIPELINE_BINARIES
    {
        return None;
    }
    let mut binaries = vec![0; handles.pipeline_binary_count as usize];
    handles.p_pipeline_binaries = binaries.as_mut_ptr();
    let read = |&binary: &khr::PipelineBinary| {
        let data_info = khr::PipelineBinaryDataInfo {
            s_type: khr::PIPELINE_BINARY_DATA_INFO,
            p_next: std::ptr::null_mut(),
            pipeline_binary: binary,
        };
        let mut binary_key = khr::PipelineBinaryKey::default();
        let mut size = 0;
        let mut get = |size: &mut usize, data: *mut c_void| {
            // SAFETY: `data` is null or has `size` bytes.
            unsafe {
                (binary_dld.get_pipeline_binary_data)(
                    device,
                    &raw const data_info,
                    &raw mut binary_key,
                    size,
                    data,
                )
            }
        };
        if get(&mut size, std::ptr::null_mut()) != vk::Result::SUCCESS || size == 0 {
            return None;
        }
        let mut data = vec![0u8; size];
        if get(&mut size, data.as_mut_ptr().cast()) != vk::Result::SUCCESS {
            return None;
        }
        data.truncate(size);
        Some(driver_blobs::PipelineBinary { key: key_bytes(&binary_key)?, data })
    };
    let captured = if create(&mut handles) == vk::Result::SUCCESS {
        binaries.iter().map(read).collect::<Option<Vec<_>>>()
    } else {
        None
    };
    binary_dld.destroy_binaries(&binaries);
    captured.map(|binaries| driver_blobs::PipelineBinaries { binaries, ..Default::default() })
}

/// Shader cache v2's driver layer on VK_KHR_pipeline_binary, which only v2 enables, and only on
/// drivers that don't prefer their own cache (Device). A pipeline is built from the binaries stored
/// for its v2 key when the driver's key of its create info is still theirs; otherwise, or when the
/// driver refuses them, it is compiled and the driver's binaries of it replace them. Elsewhere the
/// VkPipelineCache, or the driver's own disk cache, stays as it was.
pub struct PipelineBinaries {
    device: Arc<Device>,
    dld: BinaryDispatch,
    store: DriverBlobStore,
}

impl PipelineBinaries {
    /// The store beside the title's v2 log in `directory`: None unless the device enabled
    /// VK_KHR_pipeline_binary, or when the store can't start.
    #[must_use]
    pub fn open(device: &Arc<Device>, directory: &Path) -> Option<Self> {
        if !device.is_khr_pipeline_binary_supported() {
            return None;
        }
        let dld = BinaryDispatch::load(device.get_logical().dispatch())?;
        // No global key (vkGetPipelineKeyKHR without a create info): NVIDIA 610.88 overwrites the low
        // half of RDI there, a register the caller keeps. The driver version and cache UUID name the
        // driver, and each blob is checked against its pipeline's key.
        let mut pipeline_cache_uuid = *device.get_pipeline_cache_uuid();
        if device.is_bindless_bda_supported() {
            pipeline_cache_uuid[0] ^= 0xbe;
        }
        let identity = DeviceIdentity {
            vendor_id: device.get_vendor_id(),
            device_id: device.get_device_id(),
            driver_id: device.get_driver_id().as_raw() as u32,
            driver_version: device.get_driver_version(),
            pipeline_cache_uuid,
        };
        let file = directory.join(DRIVER_FILE_NAME);
        let binaries = Self::new(device, dld, file.clone(), &identity);
        match binaries.store.discarded() {
            DriverBlobDiscard::OtherIdentity => {
                log_info!("Driver blobs: the device or driver changed, starting over");
            }
            DriverBlobDiscard::NoIdentity => {
                log_warning!("Driver blobs: the file names no device, starting over");
            }
            _ => {}
        }
        if !binaries.store.active() {
            return None;
        }
        let counts = binaries.store.counts();
        log_info!(
            "Driver blobs (VK_KHR_pipeline_binary): {} pipelines stored for this driver ({} bytes) \
             in {}",
            counts.loaded,
            counts.loaded_bytes,
            file.display()
        );
        Some(binaries)
    }

    fn new(
        device: &Arc<Device>,
        dld: BinaryDispatch,
        file: PathBuf,
        identity: &DeviceIdentity,
    ) -> Self {
        Self {
            device: Arc::clone(device),
            dld,
            store: DriverBlobStore::new(file, identity, blob_options(device)),
        }
    }

    /// As `vkw::Device::create_graphics_pipeline`, for the graphics pipeline with this v2 key
    pub fn create_graphics_pipeline(
        &self,
        ci: &vk::GraphicsPipelineCreateInfo<'_>,
        cache: vk::PipelineCache,
        key: u64,
    ) -> VkResult<vkw::Pipeline> {
        self.create(ci, cache, RecordKind::GraphicsBinary, key)
    }

    /// As `vkw::Device::create_compute_pipeline`, for the compute pipeline with this v2 key
    pub fn create_compute_pipeline(
        &self,
        ci: &vk::ComputePipelineCreateInfo<'_>,
        cache: vk::PipelineCache,
        key: u64,
    ) -> VkResult<vkw::Pipeline> {
        self.create(ci, cache, RecordKind::ComputeBinary, key)
    }

    #[must_use]
    pub fn counts(&self) -> DriverBlobCounts {
        self.store.counts()
    }

    /// One log line with the counts so far; `when` names the point of the session
    pub fn log_counts(&self, when: &str) {
        let counts = self.counts();
        log_info!(
            "Driver blobs {when}: {} loaded ({} bytes), {} used, {} rejected, {} written ({} bytes)",
            counts.loaded,
            counts.loaded_bytes,
            counts.used,
            counts.rejected,
            counts.written,
            counts.written_bytes
        );
    }

    fn create<C: CreateInfo>(
        &self,
        ci: &C,
        cache: vk::PipelineCache,
        kind: RecordKind,
        key: u64,
    ) -> VkResult<vkw::Pipeline> {
        let logical = self.device.get_logical();
        let dld = logical.dispatch();
        // SAFETY: here and below, the info has lifetimes, so what it points to is alive.
        if !unsafe { takes_binaries(ci) } {
            return ci.create_normally(logical, cache);
        }
        let key_info = khr::PipelineCreateInfo {
            s_type: khr::PIPELINE_CREATE_INFO,
            p_next: std::ptr::from_ref(ci).cast_mut().cast(),
        };
        let mut pipeline_key = khr::PipelineBinaryKey::default();
        // SAFETY: the infos are alive.
        let result = unsafe {
            (self.dld.get_pipeline_key)(self.dld.device, &raw const key_info, &raw mut pipeline_key)
        };
        let driver_key =
            if result == vk::Result::SUCCESS { key_bytes(&pipeline_key) } else { None };
        let Some(driver_key) = driver_key else {
            return ci.create_normally(logical, cache);
        };
        if let Some(payload) = self.store.find(kind, key) {
            if let Some(stored) = decode_binaries(&payload)
                && stored.pipeline_key == driver_key
            {
                // SAFETY: as above.
                let pipeline = unsafe { create_from_binaries(dld, &self.dld, &stored, ci) };
                if !pipeline.is_null() {
                    self.store.used(kind, key);
                    return Ok(vkw::Pipeline::new(pipeline, dld));
                }
            }
            // Stale (new SPIR-V for this key) or refused: compiled below, and replaced
            self.store.reject(kind, key);
        }
        if self.store.full() {
            return ci.create_normally(logical, cache);
        }

        let mut capture_flags = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(
            vk::PipelineCreateFlags2KHR::from_raw(
                u64::from(ci.flags().as_raw()) | khr::PIPELINE_CREATE_2_CAPTURE_DATA,
            ),
        );
        capture_flags.p_next = ci.next();
        let mut capture_ci = *ci;
        capture_ci.set_next((&raw const capture_flags).cast());
        let mut pipeline = vk::Pipeline::null();
        // A capturing build takes no pipeline cache either
        // (VUID-vkCreateGraphicsPipelines-pNext-09617).
        // SAFETY: as above, and the chained flags are alive.
        let result =
            unsafe { capture_ci.create_raw(dld, vk::PipelineCache::null(), &mut pipeline) };
        // Destroys it when the build failed
        let pipeline = vkw::Pipeline::new(pipeline, dld);
        if result != vk::Result::SUCCESS {
            // Compiled as without the store, which reports its own errors
            return ci.create_normally(logical, cache);
        }
        if let Some(mut captured) = capture(&self.dld, *pipeline) {
            captured.pipeline_key = driver_key;
            self.store.store(kind, key, &encode_binaries(&captured));
        }
        let release = khr::ReleaseCapturedPipelineDataInfo {
            s_type: khr::RELEASE_CAPTURED_PIPELINE_DATA_INFO,
            p_next: std::ptr::null_mut(),
            pipeline: *pipeline,
        };
        // SAFETY: the pipeline was made to be captured, and its binaries are read.
        let _ = unsafe {
            (self.dld.release_captured_pipeline_data)(
                self.dld.device,
                &raw const release,
                std::ptr::null(),
            )
        };
        Ok(pipeline)
    }
}
