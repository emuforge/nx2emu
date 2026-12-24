# The graphics processor's front end

The part of the graphics processor that reads command lists, up to the calls of a renderer. It is in
`crates/nx2-gpu`. Drawing itself is not there yet: draws, clears, compute launches and copies of images are found
and counted, and nothing does them.

## Where the facts are from

- NVIDIA's class headers and its description of the unit that reads command lists, both in
  [open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc): `clc76f.h` (channel), `clc797.h` (3D), `clc7c0.h` (compute),
  `clc7b5.h` (copies), `cl902d.h` (2D) and `dev_pbdma.ref.txt`. The names of the methods in
  `crates/nx2-gpu/src/classes/` are taken out of the headers, with their notice.
- Mesa's simulator of the macro engine (`mme_tu104_sim.c`, MIT), as Lichii has it.
- Lichii at `3fe63813e4`, for what the headers do not say. Those places are named below.

## From words to methods

`pushbuffer.rs` turns words into methods. It knows no engine, so that it can run on a thread of its own later.
`gpu.rs` does what the methods say.

- A GPFIFO entry has an address, a size in words, and an opcode when the size is zero.
- A header has a method, a subchannel, a count and a form: counting up, counting up once, not counting, a value in the
  header itself, the end of the entry, and two old forms. The masks of subdevices are not understood, and are counted.
- A method whose values are not all in one entry goes on in the next, wherever that is in memory. Mario Kart World
  does this 1,008 and 2,234 times in the two recordings below. The next entry had exactly the missing values, or fewer
  and then others followed, and never more.
- A subchannel has the class that `SET_OBJECT` gives it. Methods below `0x100` are the channel's own on each subchannel.

A channel stops at a semaphore or a syncpoint whose value is not there, and no word behind it is looked at. Others
go on. When it goes on itself, the rest of its lists is read from memory again, since the game changes lists while a
channel waits (from Lichii).

`SEMAPHORED` with `ACQ_GEQ` is compared so that the value can go around. This is a guess: the header does not say it,
and Lichii compares without going around.

## Engines

- Semaphores of one, two and four words, with their reductions. The time in them only counts up. It is no real time.
- Uploads out of a list, constants, and copies from linear memory to linear memory are written to memory. Uploads and
  copies of images are counted.
- Macros run in `mme.rs`, with their reads and writes of memory. The compute class uses the programs of the 3D class
  until it loads its own (from Lichii).
- Compute launches wait for what they depend on and write their releases (`qmd.rs`). What the actions do to the
  counter, the third release, and that a release with bit 19 never makes a value smaller are Lichii's findings.
- Reports of counters, such as how many samples passed, write 1. This is a guess that draws the most. A renderer has
  to give the real number.
- Falcon method `0x2310` puts 1 into scratch register `0x3400`, which macros wait for (from Lichii).

A method that the class's header has no name for, and every use that is not understood, is counted by its name and
number. `--strict` stops at the first.

A queue of Mario Kart World has two pages for its progress. Its compute launches and 3D semaphores write the first
page, which channels wait on, and the channel's own semaphores write other counters into the second. In the two
recordings below each such release is one higher than the one before it, and no channel waits for a value of the first
page that they do not reach. Lichii copies the second page to the first. That is not needed here, and not done.

## Address spaces

`space.rs` keeps mappings as ranges with a page kind. A sparse range reads as zero, and writes to it go nowhere. In
a recording, a mapping leads to an address of the device, and a second map leads from there to memory.

## Recordings

`nx2emu-dev replay TRACE` runs a recording that Lichii made (`.lxtrace`, versions 1 and 2) and prints what was done for
each present. The state of a channel is only read from version 2.

A recording is a header of 64 bytes (`LXGTRACE`, the version, the size of the header) and one zstd stream of records:
the kind and a reserved word, the size as 64 bits, and the contents. All numbers are little-endian.

| Kind | Record | Contents |
|---|---|---|
| 1 | Config | JSON, with the memory layout |
| 2 | AddressSpace | number, bits, and the sizes of pages |
| 3, 4 | GmmuMap, GmmuUnmap | space, page kind, graphics address, device address, size, sparse |
| 5, 6 | SmmuMap, SmmuUnmap | device address, physical address, size |
| 7 | Channel | number, space |
| 8 | State | kind, channel, contents |
| 9 | Blob | a hash as its name, contents |
| 10 | Memory | physical address, size, the name of a blob |
| 11 | SnapshotEnd | the state is complete, and what follows happened in this order |
| 12 | Submit | channel, entries, words in place of entries, a copy of the words of the entries |
| 13 | Present | time, layers, fences |
| 14, 15 | Resume, End | a channel goes on, the recording is complete |

A file without its End is cut off, and the reader says so.

## What was checked

Two recordings of Mario Kart World, 30 presents each, made by Lichii while the game loads and in its opening:

| | Loading | Opening |
|---|---|---|
| Submits | 187 | 218 |
| Words | 801,797 | 7,132,127 |
| Macro calls | 103,278 | 1,133,626 |
| Clears | 385 | 961 |
| Compute launches with work | 910 | 3,403 |
| Draws, repeats for the next instance not counted | 2,650 | 57,015 |

- Records, submits, entries, words, macro calls and the methods of each class are the same as in a count by a separate
  script that reads the lists and runs nothing.
- Every present's fences are reached, and no channel waits at the end.
- Clears are the same as in Lichii's own replay of both. Compute launches are the same in the opening, and Lichii has 926
  while loading. Lichii has more draws: 2,828 and 58,654. Shaders do not run here, so the numbers that they
  leave in memory for later draws and launches are missing. That this is the whole difference is not shown.

- Lichii's generated recording of 1,200 draws and 12 clears has 1,200 pairs of a begin and an end here, and 12 clears. The
  draws count as empty: the generator sets the number of vertices before the begin, and the front end draws what is set
  between the two.

## What is missing

- Three registers of the 3D class have no name in the header: `0xf74`, `0xf7c` and `0xf80`.
- Some semaphores are written to address 0, where nothing is mapped: 154 and 424 times. Why is not known.
- Conditions on draws (`SET_RENDER_ENABLE`) are counted, and not looked at.
- Interrupts, faults, and entries with a condition.
- 2D blits, fills, and images in block-linear memory.
