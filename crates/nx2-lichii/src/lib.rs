//! The renderer of Lichii, translated file by file from its C++ (GPL-3.0-or-later). Modules, types and functions have the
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

pub use renderer::{
    Error, Given, Images, Log, MemoryUse, Messages, Options, Report, Step, VulkanRenderer,
};
pub use renderer_vulkan::vk_frame_dump::{self, Readbacks};
pub use share::{Pictures, Shared, SharedBuffer, SharedPicture};
