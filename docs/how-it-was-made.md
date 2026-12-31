# How it was made

How nx2emu was designed, ported, built, and verified by human owners working with AI agents. See
[Attribution](../ATTRIBUTION.md) for every upstream project, author, and license.

## What the owner decided, and what agents did

| Decided by the owner | Done by agents |
|---|---|
| Starting nx2emu as a `GPL-3.0-or-later` Rust port derived from an upstream C++ base (credited in `ATTRIBUTION.md`) | Auditing upstream file licenses and SPDX headers and compiling `ATTRIBUTION.md` and `deny.toml` |
| Keeping every crate `#![forbid(unsafe_code)]` except the four audited low-level crates (`nx2-mem`, `nx2-jit`, `nx2-vk`, `nx2-render`) plus C ABI/Android glue | Implementing the safe-Rust HLE kernel, services, formats, audio mixer, video wrappers, GPU front end, and `nx2-shader-recompiler` |
| Strict title-agnostic rule (`tools/agnostic.sh`): no program ID, build ID, or shader hash branches in `crates/` | Writing hardware-only implementations and maintaining `tools/agnostic.sh` checks |
| Zero console firmware, keys, or system font files; `.nx` and `.nup` containers only | Implementing `.nx`/`.nup`/NSO/ZBIC readers, clean HLE services, and merged system fonts |
| Porting the Vulkan renderer (`nx2-render`) and shader recompiler (`nx2-shader-recompiler`) into Rust for fidelity and maintainability | Translating renderer subsystems, VMA, shader front ends, SSA IR passes, Sirit-style SPIR-V emitter, and split GPU pipeline |
| Building native `x86_64` and `AArch64` JITs + fastmem (including macOS Apple Silicon 4 KiB Soft-TLB) | Implementing both emitters, signal handlers, Mach VM / `memfd` fastmem, and differential/litmus verification suites |
| Selecting release platforms, packaging standards, controller artwork standard, and logo choices | Building `apps/nx2emu`, `apps/nx2emu-libretro`, `apps/nx2emu-lab`, `apps/nx2emu-dev`, controller SVG/layout, touch controls, CI workflows, and documentation |

## How it was built, in order

1. **Workspace, formats, and A64 reference core (`nx2-types`, `nx2-formats`, `nx2-mem`, `nx2-cpu`):**
   Established the `.nx`/`.nup`/NSO/ZBIC container loaders, atomic guest physical/virtual memory
   (`fast` and `slow` backends with lockstep `compare` tests), and the 265-op A64 software-float
   interpreter verified against LLVM's disassembler and 212,495 instruction vectors executed on an
   Apple M2.
2. **HLE kernel, services, audio, and video (`nx2-kernel`, `nx2-services`, `nx2-audio`, `nx2-video`):**
   Built the 6-core scheduler, 39-bit address space, CMIF/TIPC IPC, atomic per-title saves,
   auto-documented service tables (`docs/hw/services.md`), the 5 ms audio mixer verified against
   87 deterministic reference hashes, `hwopus`/`hwacod` via libopus, and AV1/H.264/VP9 video
   decoders.
3. **GPU front end and initial clean-sheet shader/Vulkan path (`nx2-gpu`, `nx2-shader`, `nx2-vk`):**
   Implemented GPFIFO pushbuffer decoding, the Turing/Ampere MME macro engine, 3D/Compute/2D/DMA
   classes, QMD v3.0, `.lxtrace` replay, the SM86 ISA table verified against Mesa NAK, and an
   initial Vulkan 1.3 renderer with randomized device shader tests.
4. **Rust port of the Vulkan renderer and safe-Rust shader recompiler (`nx2-render`, `nx2-shader-recompiler`):**
   To match full Switch 2 Maxwell/Ampere shader and resource-cache coverage without carrying C++
   code, the Vulkan renderer (`nx2-render`) and shader recompiler (`nx2-shader-recompiler`,
   `#![forbid(unsafe_code)]`) were ported module-by-module to Rust, including VMA, ASTC/BCn texture
   codecs, `VK_EXT_descriptor_buffer`, persistent shader/pipeline caches, and MoltenVK portability.
5. **Split GPU pipeline and CPU/GPU optimization passes:**
   Introduced the concurrent `graphics` -> `draws` -> `GPURender` -> `VulkanWorker` pipeline
   (`nx2_render_follower`, `GPUSnapshot`, `GPUFencingThread`), unlent draws/clears/dispatches,
   deferred uniform streaming (`RenderInlineRing`), L3 CCD thread pinning (`nx2-types::affinity`),
   isolated NVIDIA shader disk caching, and multi-threaded frame-pipelined AV1 decoding.
6. **Native `x86_64` and `AArch64` JITs and AArch64 fastmem (`nx2-jit`, `nx2-mem`):**
   Added the custom Linux `x86_64` emitter (AVX2/FMA/F16C, hot-path traces, MME macro JIT), then
   extended `nx2-mem::fast` to AArch64 (Linux/Android 4 KiB `memfd` and macOS 16 KiB Mach VM +
   4 KiB `fast_table` bits) and added the 1:1 ARM64-on-ARM64 passthrough JIT (`nx2-jit::arm64`)
   with a zero-signal 4 KiB inline Soft-TLB on macOS Apple Silicon.
7. **Standalone app, dual-export libretro / `forge-c` live core, batch lab, controller assets, and cross-platform CI (`apps/nx2emu`, `apps/nx2emu-libretro`, `apps/nx2emu-lab`):**
   Wired `forge-app` standalone mode with its shared mini-frontend pause menu and Unix zero-copy
   presentation, dual-export libretro + `forge-c` v0.2 live-core exports, the `forge-lab`
   unattended sweep runner and interactive socket lab, Switch 2 controller SVG/layout and mobile
   touch controls, packaging, and multi-platform CI workflows across Linux (glibc/musl
   `x86_64`/`aarch64`), Android (`arm64`), macOS (`arm64` MoltenVK), iOS (`arm64` MoltenVK), and
   Windows (`x86_64`).

## Rust port methodology

`nx2-render`, `nx2-shader-recompiler`, and `nx2-audio` preserve the structure, module layout, and
invariants of the upstream C++ implementation while adopting Rust's memory safety:

- **`nx2-shader-recompiler` and `nx2-audio` enforce `#![forbid(unsafe_code)]`:** C++ pointer graphs
  and arenas become typed index pools (`object_pool.rs`) and slice-checked buffers.
- **`nx2-render` isolates `unsafe` to Vulkan FFI (`ash`), VMA allocation, and mapped staging memory:**
  every `unsafe` block is checked by clippy (`undocumented_unsafe_blocks = "deny"`).
- **Zero C/C++ emulator code in the repository:** the upstream base (see
  [Attribution](../ATTRIBUTION.md)) is treated strictly as `GPL-3.0-or-later` source and a
  behavioral reference, never linked or contacted.

## Clean-room and firmware boundaries

- **No proprietary files or keys:** nx2emu contains no console firmware, boot ROM, encryption keys,
  or commercial game assets, and refuses encrypted formats (`.nsp`, `.xci`, `.nca`).
- **No leaked documents:** hardware and service facts come solely from the public `GPL-3.0-or-later`
  upstream base and notes ([Attribution](../ATTRIBUTION.md)), NVIDIA's public `open-gpu-doc`
  headers and Shader Program Header specification, Mesa NAK and `mme_tu104_sim.c`, the Arm
  Architecture Reference Manual, and the Khronos Vulkan and SPIR-V specifications.
- **No per-game hacks:** `tools/agnostic.sh` runs in CI to forbid title ID, build ID, or shader
  hash branches inside `crates/`.

## Verification methods

- **Decoder and ISA validation:** exhaustive `2^32` A64 bit-pattern disjointness check, LLVM
  `llvm-mc` cross-check, 212,495 Apple M2 instruction vectors, and Mesa NAK SM86 encoding tests.
- **Differential JIT and memory testing:** `nx2-jit` `blocks` (4,000 blocks, 2,000 control-flow
  programs, 2,000 loops, 6-core SMC, cache reset), 32 ARM memory-ordering `litmus` tests,
  `nx2emu-dev boot --check-jit`, and `nx2-mem` `fast`-vs-`slow` `compare` tests.
- **Audio and format fixtures:** 87 deterministic `nx2-audio` reference hashes, 27 `nxformat`
  fixtures, synthetic `.nup` tests, and 20,000-table ZBIC round-trip verification.
- **Graphics validation:** `VK_LAYER_KHRONOS_validation` replays with zero validation errors,
  pixel-diff verification across split/unlent paths, and `nx2-vk` randomized device shader tests.
- **License, advisory, and docs hygiene:** `tools/check.sh` (`fmt`, `clippy -D warnings`, `tests`,
  `bins`, `agnostic`, `cargo deny check`, `forge-docs check .`).

## What this can and cannot show

- **CI tests open fixtures, not commercial titles:** GitHub CI runs all unit, differential, litmus,
  and doc/license checks, but has no access to commercial games or hardware GPUs.
- **Per-game status belongs in the compatibility database:** Passing unit tests and synthetic trace
  replays prove subsystem invariants, not that any given game plays to completion. Real-title
  evidence belongs only in the
  [compatibility database](https://emuforge.org/emulators/nx2emu/compatibility/).
- **Guesses remain documented:** Where Switch 2 hardware or service behavior is inferred rather
  than proven on console hardware, it is explicitly marked as a guess in `docs/hw/` and
  [Status](status.md).
