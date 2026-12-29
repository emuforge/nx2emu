# The graphics card

How nx2emu drives the host Vulkan 1.3 graphics card. The active renderer wired into `nx2-core` is
`crates/nx2-render`, paired with the safe-Rust shader recompiler `crates/nx2-shader-recompiler`.
An earlier clean-sheet Vulkan renderer (`crates/nx2-vk`, paired with `crates/nx2-shader`) remains
in the workspace for randomized device shader tests.

What the 3D, Compute, 2D, and DMA engine registers mean comes from NVIDIA's public class headers
([open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc)), and the renderer's cache and Vulkan
policies implement Switch 2 Maxwell/Ampere GPU semantics.

## Required host GPU and Vulkan features

`nx2-render` requires a Vulkan 1.3 implementation (native on Linux, Windows, and Android, or via
bundled `libMoltenVK.dylib` on macOS Apple Silicon) with graphics and compute queue support. When
no suitable GPU is found, `VulkanRenderer::new` returns an explicit error listing each detected
card and every missing feature or extension.

`Options::card` selects a GPU by substring match; otherwise discrete GPUs are preferred over
integrated GPUs, with software rasterizers last.

Key Vulkan capabilities used by `nx2-render`:

- **Core Vulkan 1.3 and synchronization:** timeline semaphores (`MasterSemaphore`),
  `synchronization2`, dynamic state (`EXT_extended_dynamic_state` / `EDS2` /
  `EXT_vertex_input_dynamic_state`), and Graphics Pipeline Library (`VK_EXT_graphics_pipeline_library`)
  where supported by the driver.
- **Descriptors:** native `VK_EXT_descriptor_buffer` (`DescriptorBufferRing`) whenever supported
  by the device and driver (requires `VK_KHR_buffer_device_address`), falling back automatically to
  push descriptors (`VK_KHR_push_descriptor`) or update-after-bind descriptor pools on drivers that
  do not expose descriptor buffers.
- **Mesh and task shaders:** `VK_EXT_mesh_shader` when available (`MeshShaderMode::Automatic`),
  with compute-shader fallback where needed.
- **Pipeline binaries and disk caches:** `VK_KHR_pipeline_binary` (where supported) alongside
  on-disk shader translation and Vulkan pipeline caches stored under `programs/<program>/`
  (`ShaderCacheWriter`).
- **Portability (Apple Silicon / MoltenVK):** handles Metal/MoltenVK portability constraints
  (such as primitive restart configuration, tiler render-pass sync behavior, and MoltenVK-specific
  alignment/image limits).
- **Zero-copy Unix presentation:** exports presented swapchain/blit images over
  `VK_KHR_external_memory_fd` and `VK_KHR_external_semaphore_fd` (`crates/nx2-render/src/share.rs`)
  when the host window and renderer share the same Vulkan physical device and driver UUID; falls
  back transparently to host RGBA readback on other platforms or multi-GPU setups.

## Threading and work submission

`nx2-render` integrates with `nx2-gpu`'s split pipeline ([Architecture](../architecture.md)):

- **`draws` (`GPUBack`):** updates Maxwell/Ampere 3D, Compute, 2D, and DMA engine state, tracks
  buffer/texture/query cache residency, streams small modified uniforms into `RenderInlineRing`
  (or reuses clean stream slots via `UniformStreamReuse` and a 512-slot zero-copy page memo), and
  posts unlent draws, clears (including already-zero render-target clears), DMA buffer copies/clears,
  and compute dispatches into `nx2_render_follower` using pooled `CommandArena` buffers without
  waiting.
- **`GPURender` (`vk_rasterizer.rs`):** consumes the lock-free SPSC packet ring, resolves deferred
  uniform streams and memoized inline texture handles (`DeferredHandleCache` + `RenderImageCache`)
  on its exclusive `RenderUniformResolver`, skips non-vertex dynamic state updates when only vertex
  input changed, writes descriptor buffers, and records Vulkan command chunks into
  `VulkanScheduler` (flushing on a 128-draw native budget or deferred-flush windows). Clean,
  in-flight, and completed buffer readbacks complete unlent using the active
  `gpu_modified_page_filter`; only barriered readbacks or cross-thread resource transitions drain
  `GPURender` before returning.
- **`VulkanWorker` (`vk_scheduler.rs`):** submits recorded command chunks to the Vulkan queue and
  manages frame pacing (`FramePacer`). On multi-CCD Linux CPUs, `VulkanWorker` is pinned to the
  secondary L3 cache domain so it does not contend with guest cores on the primary L3 domain.
- **`VulkanFences` and `GPUFencingThread` (`vk_master_semaphore.rs`, `fence_manager.rs`):** track
  timeline semaphore completions, retire staging/delayed-destruction resources, release syncpoints
  and guest memory holds, and write fence payloads back to guest memory in order.

## Memory, buffers, and textures

- **Host memory allocation:** `crates/nx2-render/src/vulkan_common/vma.rs` ports the Vulkan Memory
  Allocator (VMA 3.3.0, MIT) pools and sub-allocation logic to Rust, paired with a memory-usage
  budget (`MemoryUse::Conservative` / `Normal` vs `MemoryUse::Aggressive` / `High`).
- **Buffer cache (`buffer_cache/`):** maps guest physical ranges into non-overlapping GPU buffers,
  tracks guest CPU writes via `nx2-mem::Tracker::watch`, tracks GPU-written pages via
  `Tracker::mark_gpu_written` so guest CPU reads trigger `ReadBack` downloads only for ranges the
  GPU modified, and coordinates asynchronous command-list page copies (`SharedListPages`) between
  `GPUBack`, `GPURender`, and `graphics`.
- **Texture cache (`texture_cache/`):** manages Maxwell/Ampere block-linear GOB layouts (512-byte
  GOBs, 8 rows of 64 bytes, including Switch 2 vs Switch 1 GOB swizzle distinctions), render-target
  aliasing, format conversions, depth-stencil downloads, and 2D blits/DMA copies.
- **ASTC decoding and texture recompression (`textures/`):** desktop GPUs lack native ASTC
  sampling, so ASTC textures are decoded via compute shader (`astc.rs`, derived from FasTC) and
  optionally recompressed to BC3 or BC1 (`bcn.rs`, `bc_decoder.rs`) to stay within VRAM budgets
  (`--textures bc3|bc1|exact` in `nx2emu-dev`; `BC3` on GPUs with under 20 GiB VRAM).
- **Query cache (`query_cache/`):** handles occlusion/sample queries, GPU timestamps, and
  conditional rendering, including asynchronous host sync on `GPURender`.

## Shader caching and NVIDIA disk cache isolation

- **Per-title shader and pipeline cache (`shader_cache/`):** compiles shaders on a background
  worker thread pool (`shader_jobs.rs`) and persists translated shader metadata and driver pipeline
  caches in `Options::cache` (`programs/<program>/` in standalone `nx2emu`). When `async_shaders`
  is enabled, draws waiting on uncompiled graphics pipelines are skipped briefly rather than
  stalling gameplay; `nx2emu-dev replay` always compiles synchronously for repeatable output.
- **Isolated NVIDIA shader disk cache:** before Vulkan initializes on Linux (non-Android),
  `nx2_render::configure_nvidia_shader_disk_cache()` sets `__GL_SHADER_DISK_CACHE_PATH` to
  `$XDG_CACHE_HOME/nx2emu/nvidia` (or `~/.cache/nx2emu/nvidia`) and
  `__GL_SHADER_DISK_CACHE_SIZE` to 10 GiB unless already set by the user, preventing host desktop
  or other applications from evicting nx2emu's compiled driver shaders.

## Reference renderer (`crates/nx2-vk`) and device tests

`crates/nx2-vk` is the earlier clean-sheet Vulkan 1.3 renderer built alongside `crates/nx2-shader`.
It is not used by `nx2-core` at runtime, but remains in the workspace as a test harness:

- `cargo test -p nx2-vk` runs randomized compute, vertex, pixel, texture, and task/mesh shader
  verification suites on every available Vulkan 1.3 device (including `llvmpipe`) with
  `VK_LAYER_KHRONOS_validation` required, comparing GPU outputs against `nx2-shader`'s Rust IR
  evaluator.
- Its helper GLSL shaders live in `crates/nx2-vk/shaders/`, checked by `build.sh --check`.

## Validation and trace verification

`nx2emu-dev replay TRACE --frames FOLDER` replays `.lxtrace` graphics recordings through `nx2-gpu`
and `nx2-render` with `VK_LAYER_KHRONOS_validation` enabled by default (`--no-validation` turns it
off for timing). `--steps PICTURE[:FIRST[-LAST]]`, `--step-pictures each|passes`, and
`--step-buffers` inspect individual draws, render passes, compute image outputs, and GPU-vs-guest
buffer diffs.

## Known limitations and guesses

- **Non-native resolution scaling in standalone:** `nx2-render` supports resolution scaling via
  `nx2emu-dev --resolution`, but standalone `apps/nx2emu` currently hides `render_scale` and fixes
  resolution to `Native` while rescaling edge cases in shaders that read both scale and render area
  are completed.
- **Unimplemented device features:** NVIDIA DLSS, AMD FSR 4, guest HMMA matrix extensions,
  Nsight Aftermath, Android custom Adreno driver patching, and `VK_KHR_present_id2` /
  `VK_KHR_present_wait2` (not yet in `ash` 0.38) are not implemented.
- **Driver-specific workarounds:** Intel Mesa versions prior to 25.1 have descriptor-set bugs in
  mesh shader stages; upgrading to Mesa 25.1 or newer is recommended on Intel GPUs.
