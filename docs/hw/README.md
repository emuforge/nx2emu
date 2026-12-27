# The hardware

A page for each major part of the Nintendo Switch 2 and each format of its games. Each page says
what the hardware or format does, how nx2emu emulates it, where the facts come from, and what is
missing or a guess.

- [The processor](processor.md): A64 interpreter, guest memory (`fast` and `slow`, 4 KiB and macOS 16 KiB Soft-TLB), x86-64 JIT, and ARM64-on-ARM64 passthrough JIT
- [Game files](game-files.md): `.nx`, `.nup`, `main.npdm`, NSO, RomFS, and NACP
- [ZBIC](zbic.md): how ZBIC-packed NSO segments differ from Zstandard
- [The services](services.md): each HLE interface and command table, generated directly from `nx2-services`
- [Saves](saves.md): atomic per-title save layout and multi-commit protocol
- [Sound](sound.md): 5 ms frame mixer (`nx2-audio`), effects, sinks, and `hwopus` / `hwacod` Opus decoding
- [Shader instructions](shaders.md): `nx2-shader-recompiler` (active Maxwell/Ampere safe-Rust recompiler) and `nx2-shader` (SM86 ISA table and NAK cross-checks)
- [The kernel](kernel.md): 39-bit address space, 20 GiB backing pool, 6-core scheduler, synchronization, and IPC
- [The graphics front end](graphics.md): GPFIFO command lists, MME macros, compute launches, split pipeline, and `.lxtrace` recordings
- [The graphics card](graphics-card.md): active Vulkan 1.3 renderer (`nx2-render`), descriptor buffers, ASTC/BCn, shader caching, MoltenVK portability, and reference `nx2-vk` tests
