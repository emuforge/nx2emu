//! The renderer (upstream reference), translated file by file from its C++ (GPL-3.0-or-later). Modules, types and functions have the
//! names that they have there.
// The shape and the names are those of the C++, with what nothing calls yet.
#![allow(missing_docs, clippy::all, dead_code, unused_variables, non_camel_case_types)]

pub mod buffer_cache;
pub mod cache_types;
pub mod common;
pub mod compatible_formats;
pub mod delayed_destruction_ring;
pub mod dirty_flags;
pub mod fence_manager;
pub mod fermi_2d;
pub mod framebuffer_config;
pub mod gpu;
pub mod host_shaders;
pub mod invalidation_accumulator;
pub mod kepler_compute;
pub mod maxwell_3d;
pub mod maxwell_dma;
pub mod memory_manager;
pub mod nx2;
pub mod page_filter;
pub mod query_cache;
pub mod rasterizer_interface;
pub mod renderer;
pub mod renderer_vulkan;
pub mod shader_cache;
pub mod shader_environment;
pub mod share;
pub mod surface;
pub mod texture_cache;
pub mod textures;
pub mod vulkan_common;

pub use rasterizer_interface::LoadCallbackStage;
pub use renderer::{
    Error, Given, Images, LoadEvent, Log, MemoryUse, Messages, Options, Report, Step,
    VulkanRenderer,
};
pub use renderer_vulkan::vk_frame_dump::{self, Readbacks};
#[cfg(unix)]
pub use share::{DmabufFrame, DmabufResult};
pub use share::{Pictures, Shared, SharedBuffer, SharedPicture};

/// Configures NVIDIA's shader disk cache environment variables before any Vulkan/GL driver loads
/// (matching upstream `main.cpp:SetUpNvidiaShaderDiskCache`). Respects user overrides if either
/// variable is already set. Must be called once at process startup before spawning threads.
pub fn configure_nvidia_shader_disk_cache() {
    #[cfg(all(unix, not(target_vendor = "apple"), not(target_os = "android")))]
    {
        use std::path::PathBuf;

        if std::env::var_os("__GL_SHADER_DISK_CACHE_PATH").is_none() {
            let base = std::env::var_os("XDG_CACHE_HOME")
                .filter(|v| v.as_encoded_bytes().first() == Some(&b'/'))
                .map(PathBuf::from)
                .or_else(|| {
                    std::env::var_os("HOME")
                        .filter(|v| v.as_encoded_bytes().first() == Some(&b'/'))
                        .map(|h| PathBuf::from(h).join(".cache"))
                });
            if let Some(base) = base {
                let folder = base.join("nx2emu").join("nvidia");
                if std::fs::create_dir_all(&folder).is_ok() {
                    // SAFETY: called once at process startup in main() before threads are spawned
                    // or graphics drivers are loaded.
                    unsafe {
                        std::env::set_var("__GL_SHADER_DISK_CACHE_PATH", &folder);
                    }
                }
            }
        }
        if std::env::var_os("__GL_SHADER_DISK_CACHE_SIZE").is_none() {
            // SAFETY: called once at process startup in main() before threads are spawned or
            // graphics drivers are loaded.
            unsafe {
                std::env::set_var("__GL_SHADER_DISK_CACHE_SIZE", "10737418240");
            }
        }
    }
}
