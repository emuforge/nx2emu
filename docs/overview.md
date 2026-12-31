# Nintendo Switch 2 games

nx2emu emulates the Nintendo Switch 2 from `.nx` and `.nup` game files, with no console firmware,
key files, or system fonts to supply. It is under active development: [Status](status.md) says what
is implemented and what is still missing.

## Where it comes from

nx2emu is a `GPL-3.0-or-later` Rust emulator built from public emulator research and open-source
components. Its processor decoding and system register definitions follow dynarmic, its `.nx`
container reader follows nxformat, its SPIR-V shader builder follows Sirit, and its media decoding
uses `glycin-ng-rav1d` (AV1), `opusic-sys` / libopus (Opus), `rusty_h264-decoder` (H.264), and
`vp9dec` (VP9). [Attribution](../ATTRIBUTION.md) credits every upstream project, author, and
license, and [How it was made](how-it-was-made.md) records owner decisions, agent work, and
verification methods.

## What we added

- **Safe-Rust Switch 2 operating system, audio, and video stack:** a `#![forbid(unsafe_code)]`
  implementation of the Switch 2 HLE kernel (`nx2-kernel`), system and graphics services
  (`nx2-services`), `.nx`/`.nup`/NSO/ZBIC container loader (`nx2-formats`), 5 ms audio mixer
  (`nx2-audio`) with hardware Opus (`hwopus`/`hwacod`), and multi-threaded hardware video decoder
  services (`nx2-video` for AV1, H.264, and VP9) ([Architecture](architecture.md),
  [The hardware](hw/README.md)).
- **1:1 safe-Rust shader recompiler (`nx2-shader-recompiler`) and Vulkan 1.3 renderer (`nx2-render`):**
  a `#![forbid(unsafe_code)]` Maxwell and Ampere shader recompiler (SSA IR, optimization passes,
  and Sirit-style SPIR-V emitter) paired with a Vulkan 1.3 renderer supporting native
  `VK_EXT_descriptor_buffer`, on-disk shader and pipeline caching, an isolated NVIDIA shader disk
  cache, and MoltenVK portability on Apple Silicon ([Shader instructions](hw/shaders.md),
  [The graphics card](hw/graphics-card.md)).
- **Multi-stage split GPU pipeline and L3 CCD pinning:** command-list parsing (`graphics`), engine
  execution (`draws`), Vulkan command recording (`GPURender`), and queue submission (`VulkanWorker`)
  run concurrently across dedicated threads with lock-free packet rings, unlent draws and compute
  dispatches, deferred uniform streaming, and L3 cache-domain thread pinning on multi-CCD CPUs
  ([Architecture](architecture.md), [Performance](performance.md)).
- **Native x86-64 and ARM64-on-ARM64 dynamic recompilers with fastmem:** custom low-latency
  recompilers (`nx2-jit`) paired with host-mapped guest memory (`nx2-mem`) on Linux x86-64
  (AVX2/FMA/F16C, hot-path trace recompilation), Linux/Android AArch64 (1:1 ARM64 passthrough with
  4 KiB hardware fastmem), and macOS Apple Silicon (1:1 ARM64 passthrough with an exact 4 KiB
  inline Soft-TLB over contiguous guest RAM and 16 KiB phase-aligned kernel allocation)
  ([The processor](hw/processor.md), [Performance](performance.md)).
- **Standalone app, dual-export libretro / `forge-c` core, and batch lab:** desktop (Linux, macOS
  Apple Silicon, Windows), Android, and iOS app (`apps/nx2emu`) with `forge-app`'s shared
  mini-frontend in-game pause menu (16 languages with OS locale detection, DPI-aware landscape and
  portrait layouts, and mouse/keyboard/gamepad/touch navigation), Switch 2 controller mapping, flat
  settings, and atomic per-title saves, alongside a dual-export libretro + `forge-c` v0.2 shared
  library (`apps/nx2emu-libretro`) with embedded controller artwork and layout for the
  [emuforge frontend](https://emuforge.org/frontend/) and [emuserver](https://emuforge.org/server/)
  streaming, plus `apps/nx2emu-lab` for unattended sweeps and interactive sessions
  ([Using nx2emu](using.md), [Releasing](releasing.md)).
