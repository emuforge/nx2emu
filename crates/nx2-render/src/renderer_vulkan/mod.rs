//! `video_core/renderer_vulkan` (upstream reference).

pub mod blit_image;
pub mod fast_graphics_pipeline;
pub mod fixed_pipeline_state;
pub mod framebuffer_limits;
pub mod maxwell_to_vk;
pub mod nx2_list_slots;
pub mod pipeline_helper;
pub mod present;
pub mod renderer_vulkan_;
pub mod upload_batch;
pub mod vk_bindless;
pub mod vk_blit_screen;
pub mod vk_buffer_arena;
pub mod vk_buffer_cache;
pub mod vk_command_pool;
pub mod vk_compute_pass;
pub mod vk_compute_pipeline;
pub mod vk_depth_stencil_download;
pub mod vk_descriptor_pool;
pub mod vk_fence_manager;
pub mod vk_frame_dump;
pub mod vk_graphics_pipeline;
pub mod vk_master_semaphore;
pub mod vk_multi_range_buffer;
pub mod vk_pipeline_binaries;
pub mod vk_pipeline_cache;
pub mod vk_present_manager;
pub mod vk_query_cache;
pub mod vk_rasterizer;
pub mod vk_render_pass_cache;
pub mod vk_resource_pool;
pub mod vk_scheduler;
pub mod vk_shader_cache_v2;
pub mod vk_shader_util;
pub mod vk_staging_buffer_pool;
pub mod vk_state_tracker;
pub mod vk_texture_cache;
pub mod vk_update_descriptor;

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic hasher (FxHash) for Vulkan handles and internal pipeline cache keys.
#[derive(Default)]
pub(crate) struct FastHasher {
    hash: u64,
}

impl FastHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add_word(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let (chunk, rest) = bytes.split_at(8);
            self.add_word(u64::from_ne_bytes(chunk.try_into().expect("8 bytes")));
            bytes = rest;
        }
        if bytes.len() >= 4 {
            let (chunk, rest) = bytes.split_at(4);
            self.add_word(u64::from(u32::from_ne_bytes(chunk.try_into().expect("4 bytes"))));
            bytes = rest;
        }
        if bytes.len() >= 2 {
            let (chunk, rest) = bytes.split_at(2);
            self.add_word(u64::from(u16::from_ne_bytes(chunk.try_into().expect("2 bytes"))));
            bytes = rest;
        }
        if let Some(&b) = bytes.first() {
            self.add_word(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }
}

pub(crate) type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;
pub(crate) type FastHashSet<K> = HashSet<K, BuildHasherDefault<FastHasher>>;
