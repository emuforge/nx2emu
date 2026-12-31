//! `video_core/renderer_vulkan/vk_pipeline_library` (.h and.cpp) (upstream reference).
//!
//! Graphics pipeline libraries (VK_EXT_graphics_pipeline_library).
//!
//! A pipeline is linked from four parts: vertex input, pre-rasterization shaders, fragment shader
//! and fragment output. The two shader parts are what the driver spends compile time on; they are
//! built once per (SPIR-V, layout, render pass, baked state) and shared across every pipeline that
//! uses them, while the cheap vertex input and fragment output libraries are linked in a fraction
//! of a millisecond.
//!
//! Adapted there from the upstream reference PR #1177 (PantACRO4life) onto the reference shared PipelineLayoutCache and
//! fast-linked library builder.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use ash::vk;

use crate::shader_environment::log::{log_error, log_info};
use crate::vulkan_common::vulkan_wrapper::{self as vkw, VkResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GplPart {
    PreRasterization = 0,
    Fragment = 1,
    VertexInput = 2,
    FragmentOutput = 3,
}

const NUM_PARTS: usize = 4;

/// A cached shader library (its VkPipelineLayout lives in the shared PipelineLayoutCache).
#[derive(Default)]
pub struct GplLibrary {
    pub pipeline: vkw::Pipeline,
}

/// Bytes of a library key. Only whole scalar values are added, never structs with padding.
#[derive(Default)]
pub struct GplKeyWriter {
    data: Vec<u8>,
}

/// A value that a key can have
pub trait KeyScalar {
    fn write(self, data: &mut Vec<u8>);
}

macro_rules! key_scalars {
    ($($type:ty),*) => {
        $(impl KeyScalar for $type {
            fn write(self, data: &mut Vec<u8>) {
                data.extend_from_slice(&self.to_ne_bytes());
            }
        })*
    };
}
key_scalars!(u8, u16, u32, u64, i32, f32);

impl KeyScalar for [u64; 2] {
    fn write(self, data: &mut Vec<u8>) {
        self[0].write(data);
        self[1].write(data);
    }
}

impl GplKeyWriter {
    pub fn add(&mut self, value: impl KeyScalar) {
        value.write(&mut self.data);
    }

    #[must_use]
    pub fn data(self) -> Vec<u8> {
        self.data
    }
}

#[derive(Default)]
struct EntryState {
    done: bool,
    device_lost: bool,
    library: Option<Arc<GplLibrary>>,
}

#[derive(Default)]
struct Entry {
    mutex: Mutex<EntryState>,
    condition: Condvar,
}

pub struct GraphicsPipelineLibraryCache {
    entries: Mutex<HashMap<Vec<u8>, Arc<Entry>>>,

    built: [AtomicU32; NUM_PARTS],
    failed: [AtomicU32; NUM_PARTS],
    hits: [AtomicU32; NUM_PARTS],
    waited: [AtomicU32; NUM_PARTS],
    build_ns: [AtomicU64; NUM_PARTS],
    build_max_ns: [AtomicU64; NUM_PARTS],
    link_count: AtomicU32,
    link_ns: AtomicU64,
    link_max_ns: AtomicU64,
    fallbacks: AtomicU32,
    logged_builds: AtomicU32,
    total_libraries: AtomicUsize,
    window: Mutex<Instant>,
}

const PART_NAMES: [&str; NUM_PARTS] =
    ["pre-rasterization", "fragment", "vertex-input", "fragment-output"];

fn ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

impl Default for GraphicsPipelineLibraryCache {
    fn default() -> Self {
        Self {
            entries: Mutex::default(),
            built: Default::default(),
            failed: Default::default(),
            hits: Default::default(),
            waited: Default::default(),
            build_ns: Default::default(),
            build_max_ns: Default::default(),
            link_count: AtomicU32::default(),
            link_ns: AtomicU64::default(),
            link_max_ns: AtomicU64::default(),
            fallbacks: AtomicU32::default(),
            logged_builds: AtomicU32::default(),
            total_libraries: AtomicUsize::default(),
            window: Mutex::new(Instant::now()),
        }
    }
}

impl GraphicsPipelineLibraryCache {
    /// The library for `key`: built with `build` on this thread when nobody has built it yet,
    /// waited for when another thread is building it.
    ///
    /// Ordinary build failures return `Ok(None)` and are cached; transient host/device OOM
    /// failures notify current waiters with `Ok(None)` and remove the entry so subsequent requests
    /// retry. `VK_ERROR_DEVICE_LOST` is propagated to the owner, waiters, and subsequent callers.
    pub fn get_or_create(
        &self,
        part: GplPart,
        key: Vec<u8>,
        build: impl FnOnce() -> VkResult<GplLibrary>,
        name: u64,
    ) -> VkResult<Option<Arc<GplLibrary>>> {
        let index = part as usize;
        let (entry, owner) = {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            let mut owner = false;
            let entry = entries.entry(key.clone()).or_insert_with(|| {
                owner = true;
                Arc::default()
            });
            (Arc::clone(entry), owner)
        };
        if !owner {
            let mut state = entry.mutex.lock().unwrap_or_else(PoisonError::into_inner);
            if !state.done {
                self.waited[index].fetch_add(1, Ordering::Relaxed);
                while !state.done {
                    state = entry.condition.wait(state).unwrap_or_else(PoisonError::into_inner);
                }
            }
            if state.device_lost {
                return Err(vk::Result::ERROR_DEVICE_LOST);
            }
            self.hits[index].fetch_add(1, Ordering::Relaxed);
            return Ok(state.library.clone());
        }
        let begin = Instant::now();
        let mut retryable_failure = false;
        let mut device_lost = false;
        let library = match catch_unwind(AssertUnwindSafe(build)) {
            Ok(Ok(library)) => library.pipeline.is_some().then(|| Arc::new(library)),
            Ok(Err(error)) => {
                if error == vk::Result::ERROR_DEVICE_LOST {
                    device_lost = true;
                } else if matches!(
                    error,
                    vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                ) {
                    retryable_failure = true;
                }
                log_error!("GPL {} library {name:016x} failed: {error}", PART_NAMES[index]);
                None
            }
            Err(_) => {
                log_error!("GPL {} library {name:016x} failed", PART_NAMES[index]);
                None
            }
        };
        let ns = begin.elapsed().as_nanos() as u64;
        if library.is_some() {
            self.built[index].fetch_add(1, Ordering::Relaxed);
            self.total_libraries.fetch_add(1, Ordering::Relaxed);
            self.build_ns[index].fetch_add(ns, Ordering::Relaxed);
            self.build_max_ns[index].fetch_max(ns, Ordering::Relaxed);
            if ns > 2_000_000 && self.logged_builds.fetch_add(1, Ordering::Relaxed) < 400 {
                log_info!(
                    "GPL {} library {name:016x} built in {:.1} ms",
                    PART_NAMES[index],
                    ms(ns)
                );
            }
        } else {
            self.failed[index].fetch_add(1, Ordering::Relaxed);
            if retryable_failure {
                let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
                if entries.get(&key).is_some_and(|existing| Arc::ptr_eq(existing, &entry)) {
                    entries.remove(&key);
                }
            }
        }
        {
            let mut state = entry.mutex.lock().unwrap_or_else(PoisonError::into_inner);
            state.library.clone_from(&library);
            state.device_lost = device_lost;
            state.done = true;
        }
        entry.condition.notify_all();
        if device_lost {
            return Err(vk::Result::ERROR_DEVICE_LOST);
        }
        Ok(library)
    }

    pub fn record_link(&self, time: Duration) {
        let ns = time.as_nanos() as u64;
        self.link_count.fetch_add(1, Ordering::Relaxed);
        self.link_ns.fetch_add(ns, Ordering::Relaxed);
        self.link_max_ns.fetch_max(ns, Ordering::Relaxed);
    }

    pub fn record_fallback(&self) {
        self.fallbacks.fetch_add(1, Ordering::Relaxed);
    }

    /// Logs the counters of the last 10 s, when there were any.
    pub fn report(&self) {
        {
            let mut window = self.window.lock().unwrap_or_else(PoisonError::into_inner);
            let now = Instant::now();
            if now - *window < Duration::from_secs(10) {
                return;
            }
            *window = now;
        }
        let take = |counter: &AtomicU32| counter.swap(0, Ordering::Relaxed);
        let take_ns = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed);
        let [pre_built, frag_built, vi_built, fo_built] = self.built.each_ref().map(take);
        let [pre_hits, frag_hits, vi_hits, fo_hits] = self.hits.each_ref().map(take);
        let fast_links = take(&self.link_count);
        let [pre_failed, frag_failed, vi_failed, fo_failed] = self.failed.each_ref().map(take);
        let fallback_count = take(&self.fallbacks);
        let counts = [
            pre_built,
            frag_built,
            vi_built,
            fo_built,
            pre_hits,
            frag_hits,
            vi_hits,
            fo_hits,
            fast_links,
            pre_failed,
            frag_failed,
            vi_failed,
            fo_failed,
            fallback_count,
        ];
        if counts == [0; 14] {
            return;
        }
        let [pre_waited, frag_waited, vi_waited, fo_waited] = self.waited.each_ref().map(take);
        let [pre_ns, frag_ns, vi_ns, fo_ns] = self.build_ns.each_ref().map(take_ns);
        let [pre_max, frag_max, vi_max, fo_max] = self.build_max_ns.each_ref().map(take_ns);
        let fast_ns = take_ns(&self.link_ns);
        let fast_max = take_ns(&self.link_max_ns);
        let mean = if fast_links == 0 { 0.0 } else { ms(fast_ns) / f64::from(fast_links) };
        log_info!(
            "GPL in the last 10 s: libraries built pre-raster {pre_built} ({:.0} ms, max {:.1} \
             ms), fragment {frag_built} ({:.0} ms, max {:.1} ms), vertex-input {vi_built} ({:.0} \
             ms, max {:.1} ms), fragment-output {fo_built} ({:.0} ms, max {:.1} ms); cache hits \
             pre-raster {pre_hits} (waited {pre_waited}), fragment {frag_hits} (waited \
             {frag_waited}), vertex-input {vi_hits} (waited {vi_waited}), fragment-output \
             {fo_hits} (waited {fo_waited}); failed \
             {pre_failed}/{frag_failed}/{vi_failed}/{fo_failed}; fast links {fast_links} (mean \
             {mean:.3} ms, max {:.3} ms); monolithic fallbacks {fallback_count}; {} libraries \
             cached",
            ms(pre_ns),
            ms(pre_max),
            ms(frag_ns),
            ms(frag_max),
            ms(vi_ns),
            ms(vi_max),
            ms(fo_ns),
            ms(fo_max),
            ms(fast_max),
            self.total_libraries.load(Ordering::Relaxed)
        );
    }

    /// Releases built libraries no pipeline holds any more (their pipelines were evicted), so
    /// their driver memory goes with them. A key that failed stays so it is not retried.
    /// Returns how many were released.
    pub fn prune_unused(&self) -> usize {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        let before = entries.len();
        entries.retain(|_, entry| {
            let state = entry.mutex.lock().unwrap_or_else(PoisonError::into_inner);
            !(Arc::strong_count(entry) == 1
                && state.done
                && state.library.as_ref().is_some_and(|library| Arc::strong_count(library) == 1))
        });
        let pruned = before - entries.len();
        self.total_libraries.fetch_sub(pruned, Ordering::Relaxed);
        pruned
    }
}
