# Attribution

nx2emu is a port, and so a derived work, of Lichii. Its authors, and those of the projects it
descends from, did the research that this emulator rests on. They have no part in nx2emu: please
report its problems here, and not to them.

## The base

- **Project:** [Lichii](https://github.com/zortos293/Lichii), an emulator of the Switch and the Switch 2.
- **Authors:** the Lichii contributors, and those of the projects it descends from: Eglantine (started by
  Camille LaVey), Eden, Sudachi and yuzu. Files name the Citra, Dolphin, Skyline, Torzu and citron projects too.
- **License:** GPL-3.0-or-later (`LICENSE.txt`). Files from yuzu are GPL-2.0-or-later, which allows this
  emulator's GPL-3.0-or-later. Each file has an SPDX line, and it was checked for the parts that are ported.
- **Commit:** `3fe63813e49c1d8f64a33ba8bdea84d1ff6e3a3e` (branch `nx2`, 2026-12-23). A later fix is ported
  one at a time, and named here with its commit.
- **What is ported:** the program metadata and executables of `nx2-formats`, and four of its test files. The
  renderer, `nx2-vk`, follows `src/video_core` in how it reads the console's state and textures. The
  processor's instructions follow dynarmic, and the `.nx` reader follows nxformat (below). The sound mixer, `nx2-audio`, is ported from
  `src/audio_core/renderer`, which is from yuzu (GPL-2.0-or-later) and later work in Eden and Lichii
  (GPL-3.0-or-later). What the console's own services and driver answer comes from Lichii's notes
  (`NX2_NOTES.md`), which found much of it by disassembling games' SDK code. nx2emu relies on
  those findings and repeats none of that work.

## Parts of the base with their own authors

| Part | Authors | License | Used for |
|---|---|---|---|
| [dynarmic](https://github.com/merryhime/dynarmic), as changed in Lichii | merryhime and contributors; Eden and Lichii for later files | 0BSD, and GPL-3.0-or-later for files the forks added | the A64 decoder's bit patterns, the list and values of system registers, memory tags and pointer authentication (from files that are GPL-3.0-or-later) |
| [nxformat](https://github.com/fab918/nxformat) 1.0.3 | fab918 | MIT (`crates/nx2-formats/LICENSE-nxformat`) | the `.nx` reader, and 27 of its test files |
| [FasTC](http://gamma.cs.unc.edu/FasTC/), as changed in yuzu, Eden and Lichii | The University of North Carolina at Chapel Hill; later work by the authors of yuzu, Eden and Lichii | Apache-2.0 (`LICENSE-fastc` in `crates/nx2-lichii` and `crates/nx2-vk`), and GPL-3.0-or-later for Lichii's files | decoding ASTC textures: `crates/nx2-vk/shaders/astc.comp` follows Lichii's `astc_decode.glsl`, and the tests' model follows its `astc.cpp`. `crates/nx2-lichii/src/textures/astc.rs` is its `astc.cpp`, ported to Rust |

## Others

| What | Authors | License | Used for |
|---|---|---|---|
| [Mesa](https://gitlab.freedesktop.org/mesa/mesa)'s NAK, `sm70_encode.rs` and `ir.rs` at `f725b21c8d5c0e3498ff119969902a69f859c844` | Collabora, Ltd. (2022) and contributors | MIT | how shader instructions are encoded. `crates/nx2-shader/tests/isa/nak.sh` builds NAK's encoder to compare with ours |
| [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) 3.3.0, `vk_mem_alloc.h` | Advanced Micro Devices, Inc. (2017-2025) | MIT (the notice is in the file) | how the renderer divides the host's graphics memory: what Lichii uses of the library, ported to Rust in `crates/nx2-lichii/src/vulkan_common/vma.rs` |
| [bc_decoder](https://github.com/skyline-emu), as Lichii has it in `externals/bc_decoder` | Skyline Team and Contributors (2022); derived from [SwiftShader](https://github.com/google/swiftshader)'s `BC_Decoder.cpp`, The SwiftShader Authors (2019) | MPL-2.0 (`crates/nx2-lichii/LICENSE-bc_decoder`); SwiftShader is Apache-2.0 (the text is in `crates/nx2-lichii/LICENSE-fastc`) | decoding BC1 to BC7 textures, ported to Rust in `crates/nx2-lichii/src/textures/bc_decoder.rs` |
| [stb](https://github.com/nothings/stb)'s `stb_dxt` 1.12, as Lichii has it in `externals/stb` | fabian "ryg" giesen | MIT (the notice is in the file) | compressing textures to BC1 and BC3, ported to Rust in `crates/nx2-lichii/src/textures/bcn.rs` |
| Mesa's simulator of the macro engine, `mme_tu104_sim.c`, by way of Lichii's `macro_turing.h` | the authors of nouveau and Mesa | MIT | what the instructions of macros do (`crates/nx2-gpu/src/mme.rs`, `crates/nx2-jit/src/macros.rs`) |
| [open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc) | NVIDIA | MIT (the notice is in each file) | classes and methods of the graphics engines, and the lists of their names in `crates/nx2-gpu/src/classes/` |
| Arm Architecture Reference Manual, Vulkan and SPIR-V specifications | Arm, Khronos | documents, read for facts | the processor and the host's graphics |

- This software is based in part on the work of the Independent JPEG Group (through the
  `jpeg-encoder` crate, which writes screenshots).
