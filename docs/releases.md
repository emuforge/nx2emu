# Releases

Release notes for versioned releases of nx2emu, newest first. Update this page on `main` with a
`## <version>` section before cutting a version tag with `./harness release nx2emu <version>`.
Per-game test outcomes live in the
[compatibility database](https://emuforge.org/emulators/nx2emu/compatibility/), never here.

## 0.1.0 - Alpha baseline

First tagged alpha baseline release of nx2emu, a `GPL-3.0-or-later` Nintendo Switch 2 emulator
core in Rust. Features, performance, and platform support remain under active development.

### Game formats and no-firmware operation

- **Zero-unpack container loaders (`nx2-formats`):** Opens `.nx` (v0.2/v0.3 with CRC-32C/SHA-256
  verification and zstd block caching) and `.nup` (v1 base/update/upgrade layering) directly,
  with `main.npdm` Switch 2 `ACID` detection, NSO loading with LZ4 and [ZBIC](hw/zbic.md)
  decompression, RomFS image synthesis, and NACP metadata.
- **No console firmware, keys, or system fonts required:** Loose folders, `.nsp`, `.xci`, and
  `.nca` files are refused, and there is no decryption or key handling code.

### Hardware subsystems

- **CPU, JITs, and guest memory (`nx2-cpu`, `nx2-jit`, `nx2-mem`):** Full 265-op safe-Rust A64
  interpreter; native Linux `x86_64` dynamic recompiler (AVX2/FMA/F16C, hot-path trace
  recompilation, register caching, fastmem, and compiled MME macros); native ARM64-on-ARM64
  passthrough JIT on Linux `aarch64`, Android `arm64-v8a` (4 KiB hardware fastmem), and macOS
  Apple Silicon (Mach VM 16 KiB coalescing with an exact 4 KiB inline Soft-TLB over contiguous
  guest RAM); safe `#![forbid(unsafe_code)]` fallback memory backend (`nx2-mem::slow`) on
  Windows, iOS, and other hosts.
- **HLE kernel, services, audio, and video (`nx2-kernel`, `nx2-services`, `nx2-audio`,
  `nx2-video`):** 6-core scheduler with priority inheritance and 16 KiB phase-aligned physical
  allocation on macOS, CMIF and TIPC IPC services, atomic per-title console saves
  (`saves/<program>/`), 5 ms audio mixer (`nx2-audio`) with `hwopus`/`hwacod` via libopus, and
  multi-threaded video decoding (AV1 via `glycin-ng-rav1d`, H.264/AVC via `rusty_h264-decoder`,
  and VP9 via `vp9dec`).
- **Split GPU pipeline, safe-Rust shader recompiler, and Vulkan 1.3 renderer (`nx2-gpu`,
  `nx2-shader-recompiler`, `nx2-render`):** Concurrent `graphics` -> `draws` -> `GPURender` ->
  `VulkanWorker` pipeline with lock-free SPSC ring (`nx2_render_follower`), unlent draws and
  compute dispatches, deferred uniform streaming, safe-Rust Maxwell and Ampere shader recompiler
  (`nx2-shader-recompiler`), native `VK_EXT_descriptor_buffer`, persistent on-disk shader and
  pipeline caches (`VK_KHR_pipeline_binary`), isolated NVIDIA shader disk cache, L3 CCD thread
  pinning (`nx2-types::affinity`), MoltenVK portability on Apple Silicon and iOS, and Unix
  zero-copy external-memory frame sharing.

### Apps, pause menu, and emuforge ecosystem

- **Standalone app (`apps/nx2emu`):** Built on `forge-app` (`Pace::Own`) with the shared
  mini-frontend in-game pause menu supporting 16 languages with OS locale detection, DPI-aware
  landscape and portrait layouts, mouse/keyboard/gamepad/touch navigation, categorized display,
  audio, core, controls, and touch settings, 16 buttons and 4 analog stick axes, and atomic
  per-title saves.
- **Dual-export libretro and `forge-c` v0.2 core (`apps/nx2emu-libretro`):** Exports both
  libretro (`retro_*`) and `forge-c` v0.2 (`emuforge_*`) with embedded brand-free Switch 2
  controller SVG, normalized layout TOML, icon PNG, and canonical `.nx`/`.nup` title
  identification (`identify`). Works with:
  - **[emuforge frontend](https://emuforge.org/frontend/):** multi-system desktop and mobile app
    downloading SHA-256-verified `forge-c` cores on demand and sharing saves with standalone
    builds.
  - **[emuserver](https://emuforge.org/server/):** self-hosted library server streaming Switch 2
    games to any browser (with zero-copy external-memory / DMA-BUF presentation where supported),
    pairing with the `emuforge` app for native playback, and syncing saves across devices.
  - **Libretro front ends** (installed from standalone via `nx2emu --install-libretro DIR`).
- **Batch lab and developer CLI (`apps/nx2emu-lab`, `apps/nx2emu-dev`):** `nx2emu-lab` provides
  unattended sweeps and interactive socket sessions (`identify`, `sweep`, `summary`, `pack`,
  `serve`, `ask`); `nx2emu-dev` provides `mount`, `verify`, `boot`, and `.lxtrace` `replay`.

### Published platforms and packages

All release artifacts include `SHA256SUMS` and GitHub SLSA build provenance attestations
([Releasing](releasing.md)):

- **Linux (`x86_64` and `aarch64`, glibc 2.28+ and musl):** standalone AppImage and tarball (with
  bundled `libnx2emu_libretro.so`), dual-export libretro + `forge-c` v0.2 zip, and `nx2emu-lab`
  tarball.
- **Android (`arm64-v8a`):** signed APK (`org.emuforge.nx2emu`) and dual-export libretro +
  `forge-c` v0.2 zip.
- **macOS (`arm64`, Apple Silicon, macOS 12+):** ad-hoc signed `nx2emu.app` bundle with bundled
  `libMoltenVK.dylib` and `libnx2emu_libretro.dylib`, plus dual-export libretro + `forge-c` v0.2
  zip.
- **iOS (`arm64`):** ad-hoc IPA with bundled `MoltenVK.framework` and embedded
  `nx2emu_core.framework` zip.
- **Windows (`x86_64`):** portable `nx2emu.exe` zip (static MSVC CRT) with `nx2emu_libretro.dll`
  and dual-export libretro + `forge-c` v0.2 zip.
- **WebAssembly:** Not published; `nx2emu` is a native Vulkan 1.3 / JIT core with no `wasmemu`
  build. Browser play is supported via [emuserver](https://emuforge.org/server/) streaming.

### Known limitations

- Windows `x86_64` and iOS `arm64` currently execute on the A64 interpreter (`nx2-cpu`) and safe
  memory backend (`nx2-mem::slow`) pending platform JIT/fastmem support.
- Savestates (`forge-state`), motion sensors (gyroscope/accelerometer), HD rumble output,
  HEVC/VP8 video decoding (currently blank NV12 fallback), and exposed non-native resolution
  scaling (`render_scale`) / `texture_compression` toggles in standalone mode are not yet
  implemented.
- Packaging uses a temporary neutral placeholder icon pending final owner logo selection.

See [Using nx2emu](using.md), [Status](status.md), [Features](features.md),
[Architecture](architecture.md), [Performance](performance.md), [Releasing](releasing.md),
[Roadmap](../ROADMAP.md), and the
[compatibility database](https://emuforge.org/emulators/nx2emu/compatibility/).
