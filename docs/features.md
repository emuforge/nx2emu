# Features

nx2emu targets the
[base](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-base) that every
emuforge core shares and emulates the Nintendo Switch 2's hardware. **State** is *done*, *in
progress*, *planned*, or *not for this console* with the reason.

## The base

| Feature | State |
|---|---|
| Standalone app (`apps/nx2emu`) with window, menu, sound, gamepads, and hotkeys | done |
| Dual-export libretro and `forge-c` v0.2 live core (`apps/nx2emu-libretro`) with embedded controller SVG, layout TOML, icon, and canonical `identify` | done |
| Single multi-mode binary (`--core` alongside standalone) | planned |
| Libretro core (`apps/nx2emu-libretro`, `--install-libretro`) | done |
| WebAssembly build | *not for this console*: native Vulkan 1.3 / JIT live core (no `wasmemu` build; browser play is via `emuserver` streaming) |
| Opening a game directly from the command line or file picker with base CLI options | done |
| Shared mini-frontend pause menu (`forge-app` / `forge-menu`): 16 languages with OS locale detection, DPI-aware landscape/portrait layout, mouse/keyboard/gamepad/touch navigation, categorized display/audio/core/controls/touch settings, reset, and quit | done |
| Window and fullscreen, aspect ratio, integer scaling, VSync, on-screen FPS, screenshots | done |
| Sound output (`48 kHz` / `32 kHz` mixer + Opus) and volume | done |
| Gamepads on ports 1 to 4 (hot-plugged), keyboard, and mobile touch overlays | done |
| Standard emuforge button mapping with live per-control remapping | done |
| Persistent atomic per-title console saves (`saves/<program>/`) | done |
| Ten savestate slots with thumbnails and `--state` startup | planned ([Savestates](savestates.md)) |
| Flat settings kept between runs, applied live where possible | in progress (6 of 8 exposed in menu; `render_scale` and `texture_compression` hidden in standalone) |
| Rewind and fast forward | *not for this console*: live core with its own threads (`Pace::Own`) |
| 3D picture options (render scale, anisotropic filtering, graphics memory budget, async shaders, GPU accuracy) | in progress (anisotropic filtering, graphics memory, async shaders, and GPU accuracy done; render scale hidden in standalone) |
| Controller rumble | planned |
| Disc drive speed | *not for this console*: Switch 2 uses solid-state game cards and flash storage, not an optical drive |
| CPU backend selection (`--cpu`) | planned (`nx2-core::fastest_cpu` selects JIT automatically where supported; `nx2emu-dev` provides `--jit` / `--check-jit`) |
| Host performance profile / thread pinning | done (Linux L3 cache-domain and physical-core thread pinning in `nx2-types::affinity`) |

## The console's hardware

| Hardware | State |
|---|---|
| `.nx` (v0.2/v0.3) and `.nup` (v1) game containers, `main.npdm`, NSO (LZ4 and ZBIC), RomFS, NACP | done |
| Console regions | *not for this console*: Switch 2 titles are not region-locked (profile region/language is configurable in services) |
| Six A64 CPU cores (`nx2-cpu` interpreter; `nx2-jit` x86-64 and ARM64-on-ARM64 passthrough JITs; `nx2-mem` fastmem and 4 KiB macOS Soft-TLB) | in progress (Linux x86-64, Linux/Android ARM64, and macOS Apple Silicon JITs done; Windows x86-64 JIT planned) |
| Switch 2 HLE kernel (`nx2-kernel`) and system/graphics services (`nx2-services`) | in progress (core boot, memory, IPC, filesystem, saves, graphics sessions, audio, video, HID, and applet services implemented; secondary services ongoing) |
| Graphics front end (GPFIFO, MME macros, 3D/Compute/2D/DMA engines, QMD v3.0, sparse GMMU/SMMU, `PresentPacer`) | done |
| Maxwell and Ampere shader recompiler (`nx2-shader-recompiler`, safe Rust) | done (compute, vertex, tessellation, geometry, task, mesh, and fragment stages) |
| Vulkan 1.3 hardware renderer (`nx2-render`) with split pipeline, descriptor buffers, shader/pipeline caches, and MoltenVK portability | done |
| Sound processor mixer (`nx2-audio`) and hardware Opus (`hwopus` / `hwacod`) | done |
| Hardware video decoding (`nx2-video`: AV1, H.264/AVC, VP9) | in progress (AV1, H.264, and VP9 done; HEVC and VP8 emit blank fallback frames) |
| Joy-Con 2 and Pro Controller buttons and dual sticks | done |
| Motion sensors (gyroscope/accelerometer), HD rumble, NFC/amiibo, local wireless / network | planned |

## Extras

Everything outside the base is an
[extra](https://github.com/emuforge/harness/blob/main/guides/commandments.md#extras): an optional
crate that plugs in without changing the core. nx2emu has no extras or extra plug points yet.
