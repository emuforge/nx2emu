# Status

What works today, and what does not. [Roadmap](../ROADMAP.md) says what comes next. What games do
on nx2emu belongs in its compatibility database on emuforge.org, and never here.

## The console

No picture yet.

| Part | State |
|---|---|
| Processor | Interpreter for the whole instruction table, compared with an Apple M2. No recompiler |
| Kernel | Threads, memory, waits, events, messages, shared and transfer memory. Code that a game makes is not there |
| Services | What a title needs to start, saves, the graphics server's sessions. No input, no sound |
| Shaders | Compute programs with integers, 32-bit floats and branches become SPIR-V. No graphics stages, no textures |
| Graphics processor | Interfaces only |
| Game files | `.nx` with its updates. Modules packed with LZ4 or ZBIC. `.nup` is refused |

## The app

There is only the developer program `nx2emu-dev`: `mount`, `verify` and `boot`.

## Commandments not kept yet

[What every core has to have](https://github.com/emuforge/harness/blob/main/guides/commandments.md),
and what is missing here. Take a row out when a test shows that it is kept.

| | Missing |
|---|---|
| 1 to 9 | everything: no title gets to a picture yet |

## Known gaps and guesses

- A mesh program with textures needs Mesa 25.1 or newer on Intel's cards. With an older one its draw is left out. One such
  program is known, with one draw in each picture.

The pages in [`docs/hw/`](hw/README.md) name the guesses, each at its place. The larger ones: which address space of the driver
belongs to which number of the graphics server, what several of the server's constants mean, and memory tagging and
signed pointers, which are not modelled.
