# Roadmap

Where nx2emu is going. [Status](docs/status.md) says where it is today.

## Completed milestones

1. **Formats, memory, and A64 reference core:** `.nx`/`.nup`/NSO/ZBIC readers (`nx2-formats`),
   atomic guest memory (`nx2-mem` `fast` and `slow`), and the 265-op A64 interpreter (`nx2-cpu`).
2. **HLE kernel, services, audio, and video:** 6-core scheduler, 39-bit address space, CMIF/TIPC
   IPC, atomic per-title saves, 5 ms audio mixer (`nx2-audio`) + `hwopus`/`hwacod`, and
   AV1/H.264/VP9 video decoding (`nx2-video`).
3. **GPU front end, safe-Rust shader recompiler, and Vulkan 1.3 renderer:** GPFIFO/MME/QMD front
   end (`nx2-gpu`), 1:1 safe-Rust Maxwell/Ampere shader recompiler (`nx2-shader-recompiler`), and
   Vulkan 1.3 renderer (`nx2-render`) with native `VK_EXT_descriptor_buffer` and persistent caches.
4. **Split GPU pipeline and native JITs:** concurrent `graphics` -> `draws` -> `GPURender` ->
   `VulkanWorker` pipeline with unlent draws/dispatches and L3 CCD pinning; Linux `x86_64` JIT
   (AVX2/FMA/F16C) and ARM64-on-ARM64 passthrough JIT for Linux/Android (4 KiB fastmem) and macOS
   Apple Silicon (4 KiB inline Soft-TLB + MoltenVK).
5. **Standalone app, dual-export libretro / `forge-c` core, batch lab, controller art, and CI packaging:**
   `apps/nx2emu`, `apps/nx2emu-libretro`, `apps/nx2emu-lab`, Switch 2 controller SVG/layout, mobile
   touch controls, and cross-platform CI packaging (Linux glibc/musl `x86_64`/`aarch64`, Android
   `arm64`, macOS `arm64`, iOS `arm64`, Windows `x86_64`).

## What comes next

6. **Logo and initial alpha release:** owner selection of the `assets/logo/` SVGs, final packaging
   icons, and the first tagged alpha release (`docs/releases.md`).
7. **Windows `x86_64` JIT and fastmem:** native Windows `x86_64` code cache, SEH fault handler,
   and fastmem mapping so Windows runs at JIT speed instead of the interpreter.
8. **Compatibility database sweeps:** populate and publish initial compatibility results from
   `apps/nx2emu-lab` to `emuforge.org`.
9. **Savestates (`forge-state`):** coordinated live-core quiescence, GPU-to-guest coherence, and
   versioned, layout-pinned savestate sections while keeping console saves separate.
10. **Remaining base and hardware features:** exposing non-native resolution scaling in standalone
    mode, motion sensors and HD rumble, HEVC/VP8 video decoders, remaining HLE services, and an
    automated cross-commit speed standard.

nx2emu is complete when it keeps all ten of
[the commandments](https://github.com/emuforge/harness/blob/main/guides/commandments.md).
[Status](docs/status.md) tracks every commandment that still has open items.
