# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on nx2emu belongs in the compatibility database on emuforge.org, and never here.

## The console

Every major subsystem lives in its own crate with shared primitives in `nx2-types`
([Architecture](architecture.md)).

| Subsystem | Crate | State |
|---|---|---|
| A64 processor interpreter | `nx2-cpu` | Implemented (`#![forbid(unsafe_code)]`; 265-op decode table covering integers, branches, loads/stores, exclusives/LSE atomics, vectors/dot-product/SQRDMLAH, software half/single/double FP with exact FPSR flags, AES/PMULL/SHA-1/SHA-256; verified against LLVM and Apple M2 instruction vectors; FCADD/FCMLA/SHA-3/SHA-512/SM3/SM4 missing; pointer authentication and MTE stubbed) |
| Dynamic recompilers (x86-64, ARM64, MME macros) | `nx2-jit` | Implemented on Linux `x86_64` (custom emitter requiring BMI1/BMI2/LZCNT/SSE4.2/PCLMULQDQ/AVX2/FMA/F16C, hot-path trace recompilation, register caching, fastmem, and compiled MME macros) and `AArch64` on Linux, Android, and macOS Apple Silicon (1:1 ARM64 passthrough JIT with `V0..V31`/`NZCV`/`FPCR`/`FPSR` + 21 GPRs in hardware; 4 KiB hardware fastmem on Linux/Android; exact 4 KiB inline Soft-TLB with zero-signal `EXIT_MEM_MISS` on 16 KiB macOS). Differential-tested (`blocks` and 32 `litmus` suites). Not yet implemented on Windows `x86_64` or iOS `arm64` (both use the interpreter) |
| Guest physical and virtual memory | `nx2-mem` | Implemented (`fast` backend with 512 GiB host-mapped 39-bit `host_view`, atomic page-version exclusive monitor, and GPU write/read-back tracking on Linux `x86_64`/`aarch64`, Android `aarch64`, and macOS `aarch64` via Mach VM with 16 KiB coalescing and 4 KiB `fast_table` bits; `#![forbid(unsafe_code)]` `slow` backend on Windows, iOS, and other hosts; fast-vs-slow `compare` tests pass) |
| Game containers and executables | `nx2-formats` | Implemented (`#![forbid(unsafe_code)]`; `.nx` v0.2/v0.3 with CRC-32C/SHA-256 verification and zstd block cache, `.nup` v1 reader with base/update/upgrade layering, `main.npdm` Switch 2 ACID detection, NSO loader with LZ4 and [ZBIC](hw/zbic.md) decompression, RomFS image builder, and NACP control metadata; refuses NSP/XCI/NCA) |
| HLE kernel | `nx2-kernel` | Implemented (`#![forbid(unsafe_code)]`; 6-core scheduler with priority inheritance and preemption deferral, 39-bit address space over 20 GiB backing pool with 16 KiB phase-aligned allocation on macOS, memory holds for async GPU lifetimes, arbitrated locks/condvars/64-bit address arbiters/events, CMIF and TIPC IPC with domain sessions and async worker threads; JIT user-code creation, `MapTransferMemory`, and user-created server sessions missing) |
| System and graphics HLE services | `nx2-services` | Implemented (`#![forbid(unsafe_code)]`; auto-documented command tables in [The services](hw/services.md) covering `sm:`, `fsp-srv` with atomic [Saves](hw/saves.md), `nvdrv` / Switch 2 graphics sessions (`nvgpu`, spaces, channels, sparse tiles, syncpoints), `vi`/`display`, `hid`, `am`/`applet`, `audren:u`/`audout:u`/`auddmg`, `hwopus`/`hwacod` via libopus, `nx2:vdecsvc`, `time`, `set`, `acc`, `pl` merged fonts, `ro`, `aoc`, `apm`, `nifm`, `bsd`, `lm`, and more; unimplemented commands log once and return errors) |
| Sound mixer | `nx2-audio` | Implemented (`#![forbid(unsafe_code)]`; 5 ms frame mixer at 48 kHz / 32 kHz, PCM16/F32/ADPCM voices, resampling, biquad filters, splitters, delay, reverb, I3DL2 reverb, limiter, compressor, Aux/Capture effects, device/circular sinks; verified against 87 reference cases; voice-drop budgeting and memory-pool attachment validation omitted) |
| Video decoders | `nx2-video` | Implemented (`#![forbid(unsafe_code)]`; multi-threaded frame-pipelined AV1 via `glycin-ng-rav1d` with assembly enabled, H.264/AVC via `rusty_h264-decoder`, VP9 via `vp9dec`, NV12 output and PTS reordering; HEVC and VP8 emit neutral black NV12 fallback frames) |
| GPU front end and split pipeline | `nx2-gpu` | Implemented (`#![forbid(unsafe_code)]`; GPFIFO/pushbuffer parser, Turing/Ampere macro engine + memoization, 3D/Compute/2D/DMA classes, QMD v3.0 compute launches, GMMU/SMMU address spaces, `PresentPacer`, `.lxtrace` replay, and split front/back/render pipeline with lock-free SPSC `nx2_render_follower` ring and `GPUSnapshot`) |
| Safe-Rust shader recompiler | `nx2-shader-recompiler` | Implemented (`#![forbid(unsafe_code)]`; Maxwell and Ampere shader front ends, SSA IR and optimization passes, and Sirit-style SPIR-V backend supporting compute, vertex, tessellation, geometry, task, mesh, and fragment stages) |
| Vulkan 1.3 renderer | `nx2-render` | Implemented (Vulkan 1.3 renderer using `ash` and ported VMA; split `GPURender` + `VulkanWorker` + `GPUFencingThread` threads, unlent draws/dispatches, deferred uniform streaming, buffer/texture/query caches, ASTC decode and BC1/BC3/exact modes, native `VK_EXT_descriptor_buffer`, persistent on-disk shader/pipeline caches and `VK_KHR_pipeline_binary`, isolated NVIDIA shader disk cache, MoltenVK portability on macOS, and Unix zero-copy external-memory presentation) |
| Reference ISA/Vulkan crates | `nx2-shader`, `nx2-vk` | Maintained in workspace (`nx2-shader` provides the SM86 ISA table, disassembler, assembler, NAK cross-checker, and earlier SPIR-V translator; `nx2-vk` is the earlier clean-sheet Vulkan renderer retained with its device shader tests; `nx2-core` uses `nx2-render` + `nx2-shader-recompiler`) |
| Machine coordinator | `nx2-core` | Implemented (`#![forbid(unsafe_code)]`; wires kernel, services, GPU front end, `nx2-render` renderer, `fastest_cpu`, `HostClock`, and `Live` background thread wrapper for front ends) |

## The app

- `apps/nx2emu`: standalone desktop (Linux glibc/musl `x86_64`/`aarch64`, macOS Apple Silicon
  `arm64`, Windows `x86_64`), Android (`arm64-v8a`), and iOS (`arm64`) app on `forge-app`
  (`Pace::Own` live core) with the shared mini-frontend in-game pause menu (16 languages with OS
  locale detection, DPI-aware landscape/portrait layouts, mouse/keyboard/gamepad/touch navigation,
  and categorized display/audio/core/controls/touch settings), opening `.nx` and `.nup` files,
  exposing 16 buttons and 4 stick axes, 8 flat settings (6 visible in the menu, 2 hidden while
  non-native scaling edge cases are finalized), persistent atomic per-title saves, persistent
  shader/pipeline caches, and Unix zero-copy presentation ([Using nx2emu](using.md)).
- `apps/nx2emu-libretro`: dual-export libretro (`retro_*`) and `forge-c` v0.2 (`emuforge_*`)
  live-core shared library (`cdylib`, plus embedded iOS `nx2emu_core.framework`) exporting
  `nx2emu::CORE` and `nx2emu::ASSETS` (embedded Switch 2 controller SVG, normalized layout TOML,
  icon PNG, and canonical `.nx`/`.nup` title identification) for libretro front ends, the
  [emuforge frontend](https://emuforge.org/frontend/), and [emuserver](https://emuforge.org/server/),
  installed alongside standalone packages via `--install-libretro`.
- `apps/nx2emu-lab`: unattended batch sweep runner and interactive Unix-socket lab (`identify`,
  `sweep`, `summary`, `pack`, `serve`, `ask`) built on `forge-lab`.
- `apps/nx2emu-dev`: headless developer CLI implementing `mount`, `verify`, `boot` (with JIT,
  `--check-jit`, SVC trace, frame dumping, input scripts, WAV audio capture, timing logs, thread
  dumps, and per-draw step dumps), and `replay` for `.lxtrace` graphics recordings
  ([Development](development.md)).
- `apps/nx2emu-wasm`: not applicable (native Vulkan 1.3 / JIT live core; browser play is via
  [emuserver](https://emuforge.org/server/) streaming).

## Commandments not kept yet

[The ten commandments](https://github.com/emuforge/harness/blob/main/guides/commandments.md), and
what is still missing here. Remove a row once tests verify that it is kept.

| | Missing |
|---|---|
| 1 | Dual-export libretro and `forge-c` v0.2 (`apps/nx2emu-libretro`) is exported; full front-end control coverage for hidden settings and live diagnostics is still maturing |
| 2 | Standalone (`apps/nx2emu`) and dual-export core (`apps/nx2emu-libretro`) are separate artifacts rather than one multi-mode binary |
| 3 | Runs without console firmware, keys, or system fonts via HLE; some secondary system services and applets remain unimplemented |
| 4 | 16 buttons, 4 stick axes, controller SVG/layout, and touch controls are implemented; motion sensors (gyroscope/accelerometer) and HD rumble output are not wired yet |
| 5 | Flat settings list is implemented, but `render_scale` and `texture_compression` remain hidden in standalone mode until non-native rescaling edge cases are resolved |
| 6 | Atomic per-title console saves are preserved, but `forge-state` savestates are not yet implemented ([Savestates](savestates.md)) |
| 7 | Hardware-only and title-agnostic (`tools/agnostic.sh` enforced); remaining hardware gaps include HEVC/VP8 video decoders, some A64 optional crypto/complex FP instructions, and unimplemented HLE services |
| 8 | Standard build and major CPU/GPU optimizations are in place ([Performance](performance.md)), but an automated cross-commit speed standard and a Windows `x86_64` JIT/fastmem backend are not yet implemented |
| 9 | Unit, differential, litmus, Vulkan validation replay, and `apps/nx2emu-lab` tests pass, but public compatibility database sweeps have not been published yet |

Commandment 10 is kept: all code is Rust under `GPL-3.0-or-later`, `#![forbid(unsafe_code)]` is
enforced on every crate outside the four audited low-level crates (`nx2-mem`, `nx2-jit`, `nx2-vk`,
`nx2-render`) plus C ABI/Android glue, every upstream license is credited in
[Attribution](../ATTRIBUTION.md), and `cargo deny check` enforces licenses and advisories in CI.

## Known gaps and guesses

- **Windows and iOS run the interpreter:** `nx2-mem::fast` and `nx2-jit` currently target Linux
  (`x86_64`, `aarch64`), Android (`aarch64`), and macOS (`aarch64`). Windows `x86_64` and iOS
  `arm64` compile and run using `nx2-mem::slow` and `nx2-cpu::Interpreter`.
- **Non-native resolution scaling in standalone:** `render_scale` is hidden in `apps/nx2emu` while
  edge cases in shaders that read both render scale and render area are finalized.
- **CPU architectural omissions:** `FCADD`, `FCMLA`, `SHA-3`, `SHA-512`, `SM3`, and `SM4` are not
  implemented; pointer authentication is a no-op with a guessed `PACGA`; memory tagging (MTE) reads
  zero tags; plain non-atomic stores of an unchanged value do not invalidate exclusive monitors
  ([The processor](hw/processor.md)).
- **Video codecs:** HEVC and VP8 sessions currently decode to neutral black NV12 frames; AV1,
  H.264/AVC, and VP9 decode natively.
- **Savestates:** `forge-state` savestates are not yet implemented ([Savestates](savestates.md)).
- **Logo finalization:** `assets/logo/` awaits the owner's final logo selection; packaging uses a
  temporary neutral placeholder icon until then.
- Each page in [The hardware](hw/README.md) documents subsystem-specific guesses and unimplemented
  details.
