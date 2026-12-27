# Releases

Release notes for versioned releases of nx2emu, newest first. Update this page on `main` with a
`## <version>` section before cutting a version tag with `./harness release nx2emu <version>`.
Per-game test outcomes live in the
[compatibility database](https://emuforge.org/emulators/nx2emu/compatibility/), never here.

## Unreleased

No versioned release has been cut yet. Current `main` implements the full initial baseline for
Nintendo Switch 2 emulation in Rust (`GPL-3.0-or-later`), ready for an owner to cut the first
alpha release once logo selection and initial release checks are complete.

### Baseline summary

- **Game formats (`nx2-formats`):** Direct reading of `.nx` (v0.2/v0.3) and `.nup` (v1) files,
  `main.npdm` Switch 2 `ACID` detection, NSO loading with LZ4 and [ZBIC](hw/zbic.md)
  decompression, RomFS image synthesis, and NACP control metadata, with no console keys or
  firmware required.
- **CPU, JITs, and guest memory (`nx2-cpu`, `nx2-jit`, `nx2-mem`):** Full 265-op A64 interpreter,
  native Linux `x86_64` dynamic recompiler (AVX2/FMA/F16C, hot-path trace recompilation, compiled
  MME macros), native ARM64-on-ARM64 passthrough JIT for Linux `aarch64`, Android `arm64-v8a`, and
  macOS Apple Silicon, 4 KiB hardware fastmem on Linux/Android, and Mach VM 16 KiB coalescing with
  an exact 4 KiB inline Soft-TLB over contiguous guest RAM on macOS.
- **HLE kernel, services, audio, and video (`nx2-kernel`, `nx2-services`, `nx2-audio`,
  `nx2-video`):** 6-core scheduler with priority inheritance and 16 KiB phase-aligned physical
  allocation on macOS, CMIF and TIPC IPC services, atomic per-title saves (`saves/<program>/`),
  5 ms audio mixer (`nx2-audio`) with `hwopus`/`hwacod` via libopus, and multi-threaded video
  decoding (AV1 via `glycin-ng-rav1d`, H.264/AVC via `rusty_h264-decoder`, VP9 via `vp9dec`).
- **Split GPU pipeline, safe-Rust shader recompiler, and Vulkan 1.3 renderer (`nx2-gpu`,
  `nx2-shader-recompiler`, `nx2-render`):** Concurrent `graphics` -> `draws` -> `GPURender` ->
  `VulkanWorker` pipeline with lock-free SPSC ring, unlent draws and compute dispatches, deferred
  uniform streaming, 1:1 safe-Rust Maxwell and Ampere shader recompiler (`nx2-shader-recompiler`),
  native `VK_EXT_descriptor_buffer`, persistent on-disk shader and pipeline caches, isolated NVIDIA
  shader disk cache, L3 CCD thread pinning, MoltenVK portability on Apple Silicon, and Unix
  zero-copy external-memory frame sharing.
- **Apps and cross-platform packaging (`apps/nx2emu`, `apps/nx2emu-core`, `apps/nx2emu-dev`):**
  Standalone desktop and Android app (`Pace::Own`), `forge-c` v0.2 live-core shared library with
  embedded Switch 2 controller SVG and layout TOML, headless `nx2emu-dev` CLI (`mount`, `verify`,
  `boot`, `replay`), and CI release packaging for Linux (glibc/musl `x86_64`/`aarch64`), Android
  (`arm64`), macOS Apple Silicon (`arm64` MoltenVK), and Windows (`x86_64`).

### Known limitations

- Windows `x86_64` currently executes on the interpreter (`nx2-cpu`) and safe memory backend
  (`nx2-mem::slow`) pending a Windows JIT/fastmem port.
- Savestates (`forge-state`), `apps/nx2emu-lab`, motion/HD rumble output, HEVC/VP8 video decoders,
  and exposed non-native resolution scaling in standalone mode are not yet implemented.

See [Using nx2emu](using.md), [Status](status.md), [Features](features.md),
[Architecture](architecture.md), [Performance](performance.md), [Releasing](releasing.md), and
[Roadmap](../ROADMAP.md).
