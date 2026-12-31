# Architecture

How nx2emu is structured, which clocks drive it, how its CPU and split GPU pipelines run in
parallel, and where each pair of subsystems meets.

## Crates and apps

Every crate and app enforces `#![forbid(unsafe_code)]` (`tools/agnostic.sh`) except the four
audited low-level crates (`nx2-mem`, `nx2-jit`, `nx2-vk`, `nx2-render`) plus the C ABI export in
`apps/nx2emu-libretro` and Android's native activity glue in `apps/nx2emu`.

### Core crates (`crates/`)

| Crate | `unsafe` | Role |
|---|---|---|
| `nx2-types` | forbidden | Shared addresses (`VAddr`, `PAddr`, `GpuVa`, 4 KiB `PAGE_SIZE`), `COUNTER_HZ` (31.25 MHz), `Clock`, `Fence`, `ResultCode`, `Settings`, and L3 CCD thread pinning (`affinity`) |
| `nx2-mem` | audited | Guest physical RAM (`PhysicalMemory`), 39-bit virtual spaces (`AddressSpace`), exclusive monitor (`Version`), GPU write/read-back `Tracker`. Implements `fast` (Linux `x86_64`/`aarch64`, Android `aarch64`, macOS `aarch64` Mach VM + 4 KiB `fast_table` bits) and safe `slow` fallback |
| `nx2-cpu` | forbidden | 64-bit Arm (A64) decoder (265 ops), software-float reference `Interpreter`, `ThreadContext`, and the `Cpu` trait |
| `nx2-jit` | audited | Dynamic recompilers behind `nx2_cpu::Cpu`: Linux `x86_64` custom emitter (AVX2/FMA/F16C, hot-path traces) + MME macro JIT (`macros`), and `arm64` 1:1 ARM64-on-ARM64 passthrough JIT for Linux/Android (4 KiB hardware fastmem) and macOS Apple Silicon (4 KiB inline Soft-TLB) |
| `nx2-formats` | forbidden | Zero-unpack `.nx` (v0.2/v0.3) and `.nup` (v1) container readers, `main.npdm`, NSO loader with LZ4 and ZBIC decompression, RomFS image builder, and NACP parser |
| `nx2-kernel` | forbidden | HLE Switch 2 kernel: 6-core scheduler (`CORES = 6`), 39-bit address space over a 20 GiB backing pool (with 16 KiB phase-aligned allocation on macOS), memory holds, synchronization primitives, CMIF/TIPC IPC, and system calls |
| `nx2-audio` | forbidden | Deterministic 5 ms audio renderer mixer (48 kHz / 32 kHz): voices, resampling, filters, splitters, delay/reverb/I3DL2/limiter/compressor, Aux/Capture, and sinks |
| `nx2-video` | forbidden | Hardware video codec backends behind `Decoder`: multi-threaded AV1 (`glycin-ng-rav1d`), H.264/AVC (`rusty_h264-decoder`), VP9 (`vp9dec`), PTS reordering, NV12 output, and blank NV12 fallback for HEVC/VP8 |
| `nx2-services` | forbidden | HLE system and graphics services (`sm:`, `fsp-srv` + atomic `saves`, `nvdrv` / Switch 2 graphics sessions, `vi`, `hid`, `am`, `audren:u`/`audout:u`/`auddmg`, `hwopus`/`hwacod` via libopus, `nx2:vdecsvc`, `time`, `set`, `acc`, `pl` fonts, `ro`, `aoc`, `apm`, `nifm`, `bsd`, `lm`, etc.) |
| `nx2-gpu` | forbidden | Graphics processor front end (`FrontEnd`), GPFIFO/pushbuffer parser, Turing/Ampere MME macro engine + memoization, 3D/Compute/2D/DMA classes, QMD v3.0, GMMU/SMMU `Space`, `PresentPacer`, `.lxtrace` replay, and split-GPU pipeline (`split`, `nx2_render_follower`, `GPUSnapshot`) |
| `nx2-shader-recompiler` | forbidden | Safe-Rust Maxwell and Ampere shader recompiler: front-end decoders, SSA IR and optimization passes, and Sirit-style SPIR-V emitter |
| `nx2-render` | audited | Vulkan 1.3 renderer (`VulkanRenderer`): split `GPURender` + `VulkanWorker` + `GPUFencingThread`, VMA allocator port, buffer/texture/query caches, ASTC decode and BC1/BC3/exact compression, `VK_EXT_descriptor_buffer`, shader/pipeline caches, MoltenVK portability, and Unix zero-copy frame sharing |
| `nx2-shader` | forbidden | Clean-sheet SM86 128-bit ISA table, disassembler/assembler (checked against Mesa NAK), and SPIR-V translator used with `nx2-vk` |
| `nx2-vk` | audited | Earlier clean-sheet Vulkan 1.3 renderer retained for shader/device unit tests; `nx2-core` renders through `nx2-render` |
| `nx2-core` | forbidden | Top-level `Machine`, `HostClock`, `fastest_cpu()`, and `Live` background coordinator; the only crate front ends depend on |

### Apps (`apps/`)

| App | Role |
|---|---|
| `apps/nx2emu` | Standalone desktop (Linux, macOS, Windows), Android, and iOS app on `forge-app` (`Pace::Own`), exposing the shared mini-frontend pause menu, 16 buttons, 4 axes, 8 flat settings, atomic saves, and Unix zero-copy presentation |
| `apps/nx2emu-libretro` | Dual-export libretro (`retro_*`) and `forge-c` v0.2 (`emuforge_*`) live-core shared library (`cdylib`) embedding the Switch 2 controller SVG, layout TOML, icon PNG, and canonical `.nx`/`.nup` `identify` |
| `apps/nx2emu-lab` | Unattended batch runner and interactive Unix-socket session lab (`identify`, `sweep`, `summary`, `pack`, `serve`, `ask`) built on `forge-lab` |
| `apps/nx2emu-dev` | Headless developer CLI (`mount`, `verify`, `boot`, `replay`) for inspection, tracing, JIT lockstep checking, audio/frame capture, and `.lxtrace` benchmarking |

## Clocks and timing

nx2emu is a live core (`Pace::Own`) driven by host wall-clock time wrapped in `HostClock`
(`crates/nx2-core/src/lib.rs`). When the standalone menu pauses the emulator, `HostClock` stops
advancing and subtracts the paused duration upon resume so guest timers see continuous elapsed
time without jumps.

| Clock / cadence | Rate | Owner | Role |
|---|---|---|---|
| System counter (`CNTFRQ_EL0`) | 31,250,000 Hz (`COUNTER_HZ`) | `HostClock` (`nx2-core`) | Guest `CNTPCT_EL0`, `GetSystemTick`, kernel wait deadlines, input timestamps, audio/video timestamps |
| Calendar clock | 1 Hz (Unix seconds) | `HostClock` (`nx2-core`) | `time` services |
| Display refresh (`VSync`) | 60 Hz default (up to 120 Hz if title declares capability; configurable via `Display`) | `refresh` thread + `PresentPacer` (`nx2-gpu`) | VSync events, frame interval pacing (1 to 4 refreshes), optional `fps_limit` cap |
| Sound renderer frame | 200 Hz (5 ms: 240 samples at 48 kHz or 160 samples at 32 kHz) | `sound` thread (`nx2-services`) + `nx2-audio` | Mixes voices/effects and pushes stereo PCM to `SoundOut` (`SoundFeed`) |
| GPU timestamps | Nanoseconds (`AmpereAnchor` / `GpuClock`) | `nx2-gpu` / `nx2-render` | GPU report timestamps and semaphore payloads |
| Kernel timeslice | 10 ms (for round-robin priorities 59 and core-3 priority 63) | `nx2-kernel` | Preemptive timeslice rotation on each of the 6 guest cores |

## Thread pipeline

The console runs asynchronously across dedicated OS threads so guest execution, GPU command
parsing, engine state tracking, Vulkan command recording, and Vulkan queue submission overlap:

```text
  core 0..5 (guest A64 threads, nx2-kernel / nx2-jit)
      |  IPC (nvdrv / Switch 2 graphics sessions, submits GPFIFO lists + mappings + presents)
      v
  graphics (GPU front, nx2-gpu::front)
      |  reads command lists, runs MME macros, tracks acquire semaphores & QMD launches
      |  (GPUSnapshot asynchronously snapshots mutable guest list words when needed)
      v
  draws (GPU back, nx2-gpu::split)
      |  updates 3D/Compute/2D/DMA engines, coordinates buffer/texture/query caches,
      |  streams inline uniforms & prepares unlent draws/clears/dispatches
      |  ---> lock-free SPSC ring (nx2_render_follower, 1024 preallocated slots) --->
      v
  GPURender (nx2-render::vk_rasterizer)
      |  resolves deferred uniform streams, writes descriptor buffers, records Vulkan commands
      v
  VulkanWorker (nx2-render::vk_scheduler)
      |  submits Vulkan command buffers to host GPU queue & manages frame pacing
      v
  VulkanFences + GPUFencingThread (nx2-render)
      |  tracks timeline semaphore completions, releases syncpoints & memory holds, runs callbacks
```

Additional support threads:

- **`machine` (`nx2-core::live`):** supervises `Machine::run`, pause/resume transitions, and
  shutdown signaling for `apps/nx2emu`, `apps/nx2emu-libretro`, and `apps/nx2emu-lab`.
- **`ShaderCacheWriter` & shader compile pool (`nx2-render::shader_cache`):** compiles SPIR-V
  modules and Vulkan pipelines in parallel and persists cache entries to disk.
- **`sound` (`nx2-services`):** ticks the 5 ms audio renderer and feeds `SoundOut`.
- **`inputs` (`nx2-services::hid`):** updates shared HID ring buffers at console sampling cadence.
- **`video` (`nx2-services::video`):** decodes AV1/H.264/VP9 packets asynchronously via `nx2-video`
  (AV1 itself uses up to 6 `rav1d` worker threads with a 4-frame decode pipeline).
- **`refresh` (`nx2-gpu::front`):** signals display VSync events on the display cadence.
- **IPC worker pool (`nx2-kernel::work`):** runs blocking service calls (such as large RomFS reads)
  off the kernel lock.

### L3 cache-domain thread pinning (`nx2-types::affinity`)

On Linux, `nx2-types::affinity` discovers physical cores, SMT siblings, efficiency classes, and L3
last-level cache domains from `/sys/devices/system/cpu/` and applies a deterministic pinning plan:

- **Dual-CCD CPUs with 8+ performance cores per CCD (e.g. 8+8):** pins `graphics`, `draws`, and
  `GPURender` onto dedicated physical cores 1, 2, and 3 (exclusive of their SMT siblings) inside
  the primary L3 domain, keeps `core 0..5` on the remaining cores of that same primary L3 domain
  (avoiding cross-CCD misses between guest cores and the GPU front/back/render threads), and
  offloads `VulkanWorker` to the secondary L3 domain.
- **Dual-CCD CPUs with 6+6 cores:** pins `graphics`, `draws`, and `GPURender` on the primary CCD,
  allows guest cores across remaining performance cores on both CCDs, and offloads `VulkanWorker`
  to the secondary CCD.
- **Single-CCD 6+ performance cores:** pins `graphics` and `draws` (plus `GPURender` at 8+ cores)
  to dedicated physical cores; guest cores and `VulkanWorker` share the remaining performance cores.
- **4-core / 8-thread uniform SMT CPUs:** reserves physical core 1 for `draws` (`GPUBack`), while
  all other roles share the remaining three cores. Smaller or non-SMT 4-core CPUs skip pinning.

## Where parts meet

| Pair | Interface | Synchronization and who can hold up whom |
|---|---|---|
| Guest CPU (`nx2-cpu`/`nx2-jit`) <-> Guest RAM (`nx2-mem`) | Atomic copy/CAS primitives; 39-bit `host_view` (Linux/Android) or 4 KiB `fast_table` + `phys_base` (macOS); 256-entry exclusive `Version` monitor | No Rust reference to guest RAM is ever handed out. Write-watched or GPU-written pages trap (via `SIGSEGV`/`SIGBUS` on hardware fastmem or `EXIT_MEM_MISS` on macOS Soft-TLB) and invoke `Tracker` before completing |
| Guest CPU <-> Kernel (`nx2-kernel`) | `SVC`, `BRK`, and memory faults exit `Cpu::run` back to the core's kernel loop | Single kernel lock serializes handle tables, scheduler queues, memory mappings, and waits; stateless SVCs and uncontended `SignalToAddress` complete lock-free, and external event signals wake core 0 through an atomic `Bell` without taking the lock |
| Kernel <-> Services (`nx2-services`) | `SendSyncRequest` / `SendSyncRequestWithUserBuffer` over CMIF or TIPC sessions | Short calls answer synchronously under the kernel lock; blocking calls return an event to wait on or dispatch to the kernel's async worker threads |
| Services <-> GPU Front (`nx2-gpu::front`) | `GpuPort` trait (`create_space`, `map`, `sparse_tile`, `submit`, `present`, `syncpoints`) | Non-blocking command queue (`Job` channel); channel/space name queries answer immediately without stalling on `graphics`; memory holds keep freed physical pages reserved until GPU completion |
| GPU Front (`graphics`) <-> GPU Back (`draws`) | `nx2-gpu::split` lock-free ring + `Writes` hazard tracker + `Semaphores` | Front parses lists and runs macros ahead of Back; waits only when a list reads GPU-written command-list pages or acquires a semaphore whose promise has not landed |
| GPU Back (`draws`) <-> `GPURender` | `nx2_render_follower` lock-free 1024-slot SPSC ring (`Packet` async post vs synchronous `Lent` calls) + `RenderInlineRing` | Unlent draws, clears, and compute dispatches post asynchronously without blocking `draws`; synchronous `Lent` calls (e.g. barriered readbacks or state transitions) drain `GPURender` before returning |
| `GPURender` <-> `VulkanWorker` <-> Host GPU | `VulkanScheduler` command chunks + `MasterSemaphore` timeline semaphore | `GPURender` records command chunks; `VulkanWorker` submits to the Vulkan queue; `VulkanFences` / `GPUFencingThread` retire timeline values, write semaphore payloads back to guest RAM, and release memory holds |
| GPU Caches (`nx2-render`) <-> Guest CPU | `nx2-mem::Tracker` (`watch` write-tracking, `mark_gpu_written` read-back traps) | A guest read of GPU-written memory triggers `ReadBack`: clean, in-flight, and completed buffer readbacks resolve unlent when no GPU-modified image (`gpu_modified_page_filter`) or owed word overlaps, while live GPU dependencies stall that guest core until downloaded; a guest write to a watched page marks the range dirty for upload before the next GPU use |
| Core (`nx2-core::Live`) <-> Front end (`nx2emu` / `nx2emu-libretro`) | `forge-app::standalone::Console` (`Pace::Own`), `SoundFeed`, `Screen::share` / `Screen::pixels`, `on_picture` waker | Front end polls input into `hid::Pads`, receives wake notifications on new frames, and presents either zero-copy shared Vulkan buffers (Unix), DMA-BUF rings, or RGBA readback buffers |

## What runs late and why nothing can see it

- **Command execution, drawing, and Vulkan submission:** `graphics`, `draws`, `GPURender`, and
  `VulkanWorker` run concurrently behind the guest CPU. Guest threads only observe GPU results
  through explicit synchronization (syncpoints, channel semaphores, or reads of GPU-written memory
  protected by `Tracker::mark_gpu_written`), so out-of-order host execution remains invisible unless
  the guest synchronizes.
- **Unlent draws, compute dispatches, and deferred uniform staging:** `draws` captures state
  snapshots and small inline uniforms into `RenderInlineRing` (or reuses clean stream references)
  and posts them to `GPURender` without waiting. Any subsequent synchronous readback or resource
  hazard forces `GPURender` to drain first.
- **Asynchronous memory holds:** When a guest unmaps or frees physical pages still referenced by
  in-flight GPU lists, `nx2-kernel::pages::Holds` counts them as free in guest queries while
  preventing reuse or zeroing until `GPUFencingThread` drops the hold after the GPU timeline
  semaphore passes.
- **Asynchronous shader compilation:** When `async_shaders` is enabled (the standalone default),
  draws whose graphics pipeline is still compiling are skipped until compilation finishes on the
  background pool. This is an explicit player-facing tradeoff for smoothness and can be turned off
  in settings (and is always off in `nx2emu-dev replay`).

## Pictures, sound, and savestates

- **Pictures:** On Unix hosts where the window and `nx2-render` share the same Vulkan physical
  device and driver UUID, presented frames stay in GPU memory via `VK_KHR_external_memory_fd` and
  `VK_KHR_external_semaphore_fd` (`Screen::share`). Otherwise, `nx2-render` copies the presented
  frame to RGBA host memory (`Screen::pixels`).
- **Sound:** `nx2-services`'s `sound` thread mixes 5 ms frames through `nx2-audio` and pushes
  interleaved `i16` stereo samples into `forge-app`'s `SoundFeed` at 48,000 Hz.
- **Savestates:** Not yet implemented for this live core; see [Savestates](savestates.md).
