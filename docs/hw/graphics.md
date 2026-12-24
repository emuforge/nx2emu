# The graphics processor's front end

The part of the graphics processor that reads command lists, up to the calls of a renderer (`Renderer` in
`crates/nx2-gpu`). It does not draw: a renderer does, and the null renderer only counts what it is asked.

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
- A method whose values are not all in one entry goes on in the next, wherever that is in memory. Lists were seen to do
  this, with the missing values and never more in the next entry.
- A subchannel has the class that `SET_OBJECT` gives it. Methods below `0x100` are the channel's own on each subchannel.

A channel stops at a semaphore or a syncpoint whose value is not there, and no word behind it is looked at. Others
go on. When it goes on itself, the rest of its lists is read from memory again, since the game changes lists while a
channel waits (from Lichii).

`SEMAPHORED` with `ACQ_GEQ` is compared so that the value can go around. This is a guess: the header does not say it,
and Lichii compares without going around.

## Engines

- Semaphores of one, two and four words, with their reductions. The time in them only counts up. It is no real time.
- Uploads out of a list, constants, and copies from linear memory to linear memory are written to memory. Copies and blits
  go to the renderer first. What it leaves of images is counted, and so are uploads to images.
- Macros run in `mme.rs`, with their reads and writes of memory. The compute class uses the programs of the 3D class
  until it loads its own (from Lichii).
- Compute launches wait for what they depend on and write their releases (`qmd.rs`). What the actions do to the
  counter, the third release, and that a release with bit 19 never makes a value smaller are Lichii's findings.
- Reports of counters, such as how many samples passed, come from the renderer. The null renderer writes 1, so that what
  depends on them is drawn. No call says yet when a counter starts at zero again.
- Falcon method `0x2310` puts 1 into scratch register `0x3400`, which macros wait for (from Lichii).

A method that the class's header has no name for, and every use that is not understood, is counted by its name and
number. `--strict` stops at the first.

Memory that a game gives a queue for its progress can have two pages. Compute launches and 3D semaphores then write the
first page, which channels wait on, and the channel's own semaphores write other counters into the second. So
nothing is copied between the two, as Lichii does.

## Calls of a renderer

- A draw is handed on when its number of vertices is written between a begin and an end. Draws that a list repeats for
  the next instance are one call with more instances, as long as nothing else changes between them. The first
  instance of a call is the base out of the register plus the number of instances before it.
- Registers are in groups by their names in the header (`state.rs`). One that is not known to belong to one group
  counts as a change of all of them, except for orders and for values that calls have themselves.
- Constant buffers are found through the group that a stage is bound to. The slots of task and mesh programs are from
  Lichii. For a compute launch they are in the QMD.
- Before the front end reads memory it asks the renderer for what the card wrote there. A channel that waits has the
  renderer finish its work first, and looks again.
- A syncpoint goes up when the work before it is done.
- Draws and clears that a condition switches off are not handed on. A list can do that for single clears.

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

## How it was checked

- Two long recordings of a game's scenes, and Lichii's generated ones, run to their end. Every present's fences are
  reached, and no channel waits at the end.
- The numbers of records and submits are those of a separate reader of the format. The numbers of entries, words, macro
  calls and methods of each class are those of a separate script that only parses the lists.
- The numbers of clears are those of Lichii's own replay. Those of draws are not compared with its reference mode yet.
- The calls of the null renderer are the draws, clears and launches that were counted.
- The tests make their own lists.

## What is missing

- Three registers of the 3D class have no name in the header: `0xf74`, `0xf7c` and `0xf80`.
- Some semaphores are written to address 0, where nothing is mapped. What the console does then is not known.
- Values of root tables, conditions on compute launches, and draws whose size transform feedback or `DRAW_ZERO_INDEX` gives.
- Interrupts, faults, and entries with a condition.
- Uploads to images, and copies of images when the renderer does not do them.
