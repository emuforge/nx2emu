# Attribution

nx2emu is a Rust port, and therefore a derived work, of Lichii. Its authors, and those of the
projects it descends from, did the research that this emulator rests on. They have no part in
nx2emu: please report its problems here, and not to them.

## The base

- **Project:** [Lichii](https://github.com/zortos293/Lichii), an emulator of the Switch and the
  Switch 2.
- **Authors:** the Lichii contributors, and those of the projects it descends from: Eglantine
  (started by Camille LaVey), Eden, Sudachi, and yuzu. Upstream files also name the Citra, Dolphin,
  Skyline, Torzu, and citron projects.
- **License:** `GPL-3.0-or-later` (`LICENSE.txt`). Files from yuzu are `GPL-2.0-or-later`, which is
  compatible with this emulator's `GPL-3.0-or-later`. Each ported file carries checked SPDX
  headers.
- **Base commit:** `3fe63813e49c1d8f64a33ba8bdea84d1ff6e3a3e` (branch `nx2`, 2026-12-23), with
  subsequent fixes and subsystems ported individually.
- **What is ported:**
  - `crates/nx2-render`: 1:1 Rust port of Lichii's Vulkan renderer (`src/video_core`), buffer,
    texture, query, and shader caches, VMA integration, and split GPU pipeline.
  - `crates/nx2-shader-recompiler`: 1:1 safe-Rust port of Lichii's Maxwell and Ampere shader recompiler
    (`src/shader_recompiler`), SSA IR passes, and Sirit-style SPIR-V emitter.
  - `crates/nx2-gpu`: command-list handling, macro engine, split pipeline (`nx2_render_follower`),
    and `PresentPacer` following Lichii's `video_core`.
  - `crates/nx2-vk`: earlier clean-sheet Vulkan renderer following `src/video_core` state and
    texture semantics.
  - `crates/nx2-audio`: sound renderer mixer ported from `src/audio_core/renderer` (yuzu
    `GPL-2.0-or-later`, Eden and Lichii `GPL-3.0-or-later`).
  - `crates/nx2-formats`: program metadata (`main.npdm`), NSO, `.nup`, and four test files.
  - `crates/nx2-kernel` and `crates/nx2-services`: HLE kernel behavior and service/graphics driver
    command tables resting on Lichii's source and notes (`NX2_NOTES.md`), without repeating any
    disassembly of games' SDK code.
  - `crates/nx2-types/src/affinity.rs`: GPU and CPU thread pinning policy ported from Lichii's
    `common/core_pinning.cpp` and `common/thread.cpp` and extended with Linux sysfs L3 cache-domain
    discovery.

## Parts of the base with their own authors

| Part | Authors | License | Used for |
|---|---|---|---|
| [Sirit](https://github.com/yuzu-emu/sirit) (as in yuzu, Eden, and Lichii) | yuzu, Eden, and Lichii contributors | BSD-3-Clause (and GPL-3.0-or-later for Lichii additions) | Safe-Rust SPIR-V module builder modeled 1:1 after `Sirit::Module` in `crates/nx2-shader-recompiler/src/backend/sirit.rs` |
| [dynarmic](https://github.com/merryhime/dynarmic), as changed in Lichii | merryhime and contributors; Eden and Lichii for later files | 0BSD, and GPL-3.0-or-later for files the forks added | A64 decoder bit patterns, system registers and values, memory tagging, and pointer authentication in `crates/nx2-cpu` |
| [nxformat](https://github.com/fab918/nxformat) 1.0.3 | fab918 | MIT (`crates/nx2-formats/LICENSE-nxformat`) | `.nx` container reader and 27 test files in `crates/nx2-formats` |
| [FasTC](http://gamma.cs.unc.edu/FasTC/), as changed in yuzu, Eden, and Lichii | The University of North Carolina at Chapel Hill; later work by yuzu, Eden, and Lichii contributors | Apache-2.0 (`LICENSE-fastc` in `crates/nx2-render` and `crates/nx2-vk`), and GPL-3.0-or-later for Lichii's files | ASTC texture decoding in `crates/nx2-render/src/textures/astc.rs` and `crates/nx2-vk/shaders/astc.comp` |
| [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) 3.3.0 (`vk_mem_alloc.h`) | Advanced Micro Devices, Inc. (2017-2025) | MIT (notice in file) | Host GPU memory sub-allocation ported to Rust in `crates/nx2-render/src/vulkan_common/vma.rs` |
| [bc_decoder](https://github.com/skyline-emu), derived from [SwiftShader](https://github.com/google/swiftshader) `BC_Decoder.cpp` | Skyline Team and Contributors (2022); The SwiftShader Authors (2019) | MPL-2.0 (`crates/nx2-render/LICENSE-bc_decoder`); SwiftShader is Apache-2.0 (`crates/nx2-render/LICENSE-fastc`) | BC1 to BC7 texture decoding ported to Rust in `crates/nx2-render/src/textures/bc_decoder.rs` |
| [stb](https://github.com/nothings/stb) `stb_dxt` 1.12 | Fabian "ryg" Giesen | MIT (notice in file) | BC1 and BC3 texture compression ported to Rust in `crates/nx2-render/src/textures/bcn.rs` |
| [Mesa](https://gitlab.freedesktop.org/mesa/mesa) `mme_tu104_sim.c` (via Lichii `macro_turing.h`) | nouveau and Mesa contributors | MIT | Turing/Ampere macro engine semantics in `crates/nx2-gpu/src/mme.rs` and `crates/nx2-jit/src/macros.rs` |

## Crates, libraries, and public specifications

| What | Authors / Project | License | Used for |
|---|---|---|---|
| [emuforge/forge](https://github.com/emuforge/forge) (`forge-app`, `forge-menu`, `forge-c`) | emuforge contributors | MPL-2.0 | Standalone windowing, menu overlay, input mapping, touch controls, sound feed, and `forge-c` v0.2 live-core C ABI |
| [ash](https://github.com/ash-rs/ash) | ash contributors | MIT OR Apache-2.0 | Vulkan 1.3 FFI bindings in `crates/nx2-render` and `crates/nx2-vk` |
| [glycin-ng-rav1d](https://github.com/QaidVoid/glycin-ng-rav1d) (derived from [rav1d](https://github.com/memorysafety/rav1d) / VideoLAN `dav1d`) | ISRG / Prossimo, VideoLAN, and QaidVoid contributors | BSD-2-Clause | Multi-threaded AV1 hardware video decoding in `crates/nx2-video/src/av1.rs` |
| [opus](https://github.com/xnorpx/rust-opus) / [opusic-sys](https://github.com/DoumanAsh/opusic-sys) / [libopus](https://opus-codec.org/) | Xiph.Org Foundation, IETF, rust-opus and opusic-sys contributors | MIT OR Apache-2.0 (`opus`), BSD-3-Clause (`opusic-sys` / libopus) | `hwopus` and Switch 2 `hwacod` Opus audio decoding in `crates/nx2-services/src/opus.rs` |
| [rusty_h264-decoder](https://github.com/remade-with-rust/rusty_h264) | Mata Network | BSD-2-Clause | H.264 / AVC video decoding in `crates/nx2-video/src/h264.rs` |
| [vp9dec](https://github.com/ChanyaVRC/vp9dec) | ChanyaVRC | MIT | VP9 video decoding in `crates/nx2-video/src/vp9.rs` |
| [crc32c](https://github.com/zowens/crc32c), [lz4_flex](https://github.com/pseitz/lz4_flex), [ruzstd](https://github.com/KillingSpark/zstd-rs) | Zack Owens, Pascal Seitz, Moritz Borcherding and contributors | MIT OR Apache-2.0 / MIT | CRC-32C checksums, safe LZ4 decoding, and pure-Rust Zstandard decoding in `crates/nx2-formats` and `crates/nx2-gpu` |
| [Mesa](https://gitlab.freedesktop.org/mesa/mesa) NAK (`sm70_encode.rs` and `ir.rs` at `f725b21c8d5c0e3498ff119969902a69f859c844`) | Collabora, Ltd. (2022) and contributors | MIT | SM86 shader instruction encoding reference (`crates/nx2-shader/tests/isa/nak.sh`) |
| [open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc) | NVIDIA | MIT (notice in each file) | GPU engine class headers and method tables in `crates/nx2-gpu/src/classes/` |
| [kinnay/zbic](https://github.com/kinnay/zbic) and [Atmosphere](https://github.com/Atmosphere-NX/Atmosphere) | kinnay, Atmosphere contributors | Format documentation only (no code copied) | Understanding the ZBIC FSE table format documented in `docs/hw/zbic.md` |
| Arm Architecture Reference Manual, Khronos Vulkan and SPIR-V specifications, RFC 8878 | Arm, Khronos, IETF | Public specifications | Reference facts for A64 execution, Vulkan 1.3, SPIR-V, and Zstandard |

- This software is based in part on the work of the Independent JPEG Group (through the
  `jpeg-encoder` crate, `(MIT OR Apache-2.0) AND IJG`, which writes screenshots).
