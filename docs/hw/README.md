# The hardware

A page for each part of the Nintendo Switch 2 and each format of its games, such as a processor,
the picture, sound, cartridges or discs, and controllers. Each
one says what the part does, how nx2emu emulates it, where its facts are from, and what
is missing or a guess. Add it to `SUMMARY.md`, and list it here.

- [The processor](processor.md): what the interpreter does, and how it is checked
- [Game files](game-files.md): `.nx`, `.nup`, `main.npdm` and NSO
- [ZBIC](zbic.md): how the packed segments of newer games differ from Zstandard
- [The services](services.md): each interface with its commands, and what the answers rest on
- [Saves](saves.md): how they are kept, and what a commit does
- [Sound](sound.md): voices, mixes and effects, and how the samples are checked
- [Shader instructions](shaders.md): the 128-bit encoding, and how the table of it is checked
- [The kernel](kernel.md): memory, threads and system calls
- [The graphics front end](graphics.md): command lists, macros, compute launches and recordings
- [The graphics card](graphics-card.md): how the host's card is used, targets and clears, and memory by address
