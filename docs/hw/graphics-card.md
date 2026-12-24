# The graphics card

How `crates/nx2-vk` uses the host's card. What the 3D engine's registers mean is in NVIDIA's public class headers
(open-gpu-doc), and the base is Lichii's `video_core`.

## Which card

It needs Vulkan 1.3 with timeline semaphores, synchronization2 and dynamic rendering, one queue for graphics and compute,
images of 16384 x 16384 and 2048 layers, and 8 colour targets. A card that lacks something is refused, and the message
names what is missing. Images without a format in shaders and cube arrays are among the features. Seven extensions are needed, too: `VK_EXT_depth_clip_control`, `VK_EXT_extended_dynamic_state3`,
`VK_EXT_primitive_topology_list_restart`, `VK_EXT_provoking_vertex`, `VK_EXT_robustness2`, `VK_EXT_vertex_attribute_divisor` and
`VK_EXT_vertex_input_dynamic_state`. `Options::card` takes a part of a name. Without it, a card of its own comes before one inside of the
processor, and software comes last.

Formats are looked up on the card. For depth of 24 bits, one that has no such format gets 32-bit floats.

## Work and time

- Commands are recorded and handed in together. A timeline semaphore counts the submissions, and what a submission uses
  is kept until the card has reached its number.
- A thread waits for the numbers. It writes payloads to guest memory and calls fences, in the order of the calls.
- Every wait has a limit of 10 seconds. After that, or when the card is lost, nothing is drawn any more,
  `VulkanRenderer::failure` says why, and **fences are not called**: the work before them was not done.
- When the card did not answer, its memory is not given back, as it may still be at work.

## Targets and clears

A target is an image with the address, format, size and layers that the registers give. sRGB targets are images without
sRGB that are drawn to through an sRGB view, so that a picture is shown with the bytes that are stored.

A clear writes the pixels that the surface clip, the clear rectangle, the first scissor and the first viewport's clip have
in common, as far as `SET_CLEAR_SURFACE_CONTROL` turns them on. These differ from Lichii:

- The colour of an integer target is taken from the registers as an integer. Lichii makes one from a float.
- The stencil mask counts when the register says so, and a mask of 0 then writes nothing.
- Colour and depth targets of different sizes do not limit each other.

Guesses: the surface clip limits a clear (Lichii's reading), a lower left origin turns around the scissor only, the number
in `CLEAR_SURFACE` names the target itself and not an entry of `SET_CT_SELECT`, and the first layer of a target counts from
the start of the image.

## Memory by address

One set of buffers has the parts of main memory that the card uses, by physical address. Two buffers never overlap: a range
that touches several makes them one.

- Before commands use a range, the pages that the guest wrote since the last time are uploaded. `nx2-mem` watches them.
- Bytes that the card wrote are noted exactly. An upload leaves them alone, and their pages are marked, so that the guest's
  next access brings them back first. Nothing else is copied back.
- Data in a command list goes to guest memory at once, and to the card's copy with the next upload of the page. A payload changes
  the card's copy in order with the commands, and guest memory when they are done.
- A target is loaded from guest memory when it is new, and again when its bytes were written by something else than a draw or
  a clear. A clear of all of it loads nothing. A picture that nothing was drawn to is loaded in the same way.
- **Known limit:** when the guest's processor reads or writes the memory of a target before the target is stored, it gets the bytes
  from before the drawing, and a store that comes later can undo its write. Bringing the drawing back first would let each such access
  wait for the card.
- The time in a report is taken when the card is done with the work before it, in nanoseconds. The unit is Lichii's reading.

**Blocks.** Pixels lie in GOBs of 512 bytes, 8 rows of 64 bytes, and these in blocks (`tiles.rs`). From the top, the 9 bits
of a place in a GOB are x5 y2 x4 y1 y0 x3 x2 x1 x0. On the first Switch x4 and y1 are the other way round. Textures of BC7 and arrays of
cubes whose header has the hint bit have that older order, as Lichii found.

**ASTC.** Desktop cards cannot read it, so `astc.rs` decodes it to 8 bits a part when an image is loaded. This takes four times the
memory with blocks of 4 x 4, and more with larger ones. Texels in sRGB are rounded like the others, after Lichii, where the
specification rounds them in another way, so they can be one step off. Blocks with more range (HDR) are zeros, and are counted. Lichii
gives them colours between 0 and 1.

**Images with little memory.** The console's virtual textures can be larger than the card, with memory for a few parts. An image with
16 MB or more without guest memory gets memory on the card only for the parts that have some (sparse residency). The rest reads as
zeros, and writes there are lost. The limit of 16 MB is a choice. A card without this, such as llvmpipe, makes the whole image or fails.

**Images whose memory repeats.** A map that goes on at the other side can have the same guest memory at several places of a target.
Blocks of the card (128 x 128 pixels with 4 bytes each) that have the same guest memory in the same arrangement share the card's
memory, and only the first of them is loaded and stored. Draws to such a target wait for each other: the A750 otherwise loses up to 3
pixels beside the border between two places of one block. In a single draw it still does, when that border is not at a multiple of 4
pixels. Where memory repeats in another arrangement, each place keeps pixels of its own, and the last one that is stored stays.
llvmpipe leaves pixels out in draws to sparse images, with or without shared memory, so the tests only clear them there.

## One memory as many images

An image is found by where its bytes are, its format, size and blocks. Its bytes can be in several pieces of memory. Where a piece has no
memory it reads as zeros.

- For each byte, at most one image has something that memory does not have. That image is written to memory when something else reads
  the bytes: another image, a buffer, a copy, or a flush. Then the reader loads them. Between images, buffers and copies this stays on the
  card. It waits for the card for a guest that reads, for an image in rows, for depth with stencil, for pixels whose size is not a
  power of two, and for memory in pieces that do not start at a multiple of 16 bytes. `VulkanRenderer::report` counts it for each image.
- Drawing to an image makes all others over its bytes out of date.
- A clear of all of an image drops what others inside of its bytes had.
- A guest thread that reads memory does not see what only an image has.
- Depth of 24 bits that the card keeps in 32 is neither loaded nor written back.

## Blits

`copies.rs` does what the 2D class starts with `PIXELS_FROM_MEMORY_SRC_Y0_INT`.

- A blit that does not scale, between surfaces of one format, copies bytes. It goes from memory to memory when no image has something
  newer, so that no image is made: games copy the blocks of compressed textures as pixels of 16 bytes. Else the card copies from image
  to image.
- Any other is a draw into the destination. The program for it takes texels by numbers with 32 bits behind the point, so it is exact, and
  computes the filter itself.
- A surface can be one level of one layer of a larger image, and then that image is used.
- With the origin in the corner, the source's place is that of the middle of the first pixel. NVN's driver sends 0.5 there for a blit
  that does not scale. With the origin in the centre it is the edge of the first pixel, after Lichii.
- Not supported: operations other than a plain copy, colour keys, scaling a volume, blits inside of one image, and blits between integers and
  other numbers. The log names them.

## Copies

`dma.rs` does what the copy engine starts with `LAUNCH_DMA`, after `clc7b5.h`.

- Copies, remaps and fills work on bytes, between rows and blocks in any combination. What only images have of them goes to memory first,
  and an image over the destination is loaded again when it is used next.
- `moves.rs` does this on the card when only the card has some of the bytes, so that nobody waits. `move.comp` copies words between
  rows and blocks. Otherwise the processor copies, GOB by GOB where both sides allow it.
- It waits for the card when only that has the bytes and places are not multiples of 4 bytes, when both sides have memory in common, or
  when a remap changes the order of components.
- With a remap, lengths, widths and origins count pixels, and what lies outside of an image is left out. Both are Lichii's reading.
- A copy of rows between a page with blocks and one without keeps the order of the bytes, which is a guess: Lichii moves them inside of
  each GOB. The log says when it happens.
- Not supported: blocks wider than one GOB, and physical addresses. The log names them.

## Textures, images and storage buffers

- A texture and its sampler come from the two tables, by the handle in a constant buffer. The program says which kind of view it wants.
- An entry that is not in the table, one without memory, or one of another kind than the program's reads as zeros, as in Lichii. The report
  counts these under "seen as empty".
- An image that a program writes counts as drawn to. It has no sRGB.
- A storage buffer is as long as the word behind its pointer says, which is how NVN has it. Where that cannot be a size, up to 1 MiB is
  taken. This is a guess.

## Compute

A launch is read from its QMD (version 3.0): grid, workgroup, shared and local memory, and the program's address. Before and after each
launch there is a barrier for everything.

## Draws

A draw is recorded after everything that it needs from memory, as an upload ends a rendering. While targets stay the same and
nothing is uploaded, draws share one rendering.

- **Programs** are kept with each question that the translation asked and its answer. One is used again when its bytes are the same
  and each question has the same answer. When its memory or the mappings changed, the bytes are compared.
- **A pipeline** has two programs, the formats of the targets and the class of the topology. All other state is dynamic.
- **Constant buffers** are copied when their content is new, so that a change between two draws needs no barrier.
- **Indices** of 8 bits, quads, strips of quads, line loops and other restart indices than the largest are written anew with
  32 bits.
- **Depths** from -w to w are left to `VK_EXT_depth_clip_control`.
- A colour that the pixel program does not write leaves its target alone.
- **A target that the draw also reads.** One that it does not write is read where it is: a colour is then no target of the draw,
  and depths are tested in a layout for reading. For one that it writes, the programs get a copy made before the draw. Lichii reads the
  target itself.

Guesses: no draw needs to see its own pixels in a target that it reads, an attribute without a buffer is (0, 0, 0, 1), and the constant part of the depth bias is halved, which is Lichii's
reading.

## Programs and pipelines before they are needed

The driver takes most of the time: far more to make a pipeline than a translation takes here.

- **Threads.** Three quarters of the processors, 16 at most, make pipelines. A draw always waits for its own, as what it leaves out could
  be read much later.
- **Looking ahead.** When a draw has to wait, the renderer's thread goes through the draws and launches that are still in the queue, translates
  their programs and has their pipelines made at the same time. It takes the mappings as they are now, and the memory with
  what the command lists write to it until then. Where that is wrong, a pipeline is made that nobody needs, and the draw waits as before. Draws
  with a mesh program are not looked at, and nothing looks ahead while a launch waits.
- **The next start.** `Options::cache` is a folder for one title. `programs` has the translations, with a checksum of the program and
  the answers that each depends on, and which pipelines there were. All of them are made at the start, in the background.
  `pipelines` has the driver's own cache. A file from another version of the translator, from another card or with a
  wrong checksum is begun anew. With two consoles for one title, only the first one keeps something.
- The app has these folders in `programs/` of its data folder, by the title's number. `nx2emu-dev` has none without `--cache`.

`nx2emu-dev replay` prints how long the draws and launches of each picture waited for programs and pipelines (`programs`, in microseconds).

Measured on an Arc A750 with Mesa 25.0.7, whose own cache was off (`MESA_SHADER_CACHE_DISABLE=true`), and a processor with 32 threads. Other programs
were running at the time. Each is one run.

| | Longest wait of a picture | All waits |
|---|---|---|
| Recording of a race, 30 pictures, 493 pipelines: every pipeline made where it is used | 33.5 s | 35.2 s |
| The same, first start | 18.5 s | 19.5 s |
| The same, second start | 14 ms | 16 ms |
| Mario Kart World, the first 85 s, first start | 3.5 s | 18.6 s |
| The same, second start | 77 ms | 0.16 s |

The 30 pictures of the recording are the same in every case. Most of what is left of its first start is four waits of about 3 s, each for one pipeline that the
driver takes that long for. Three of these have a program with 150 to 250 KiB of the console's code. The front end waits for bytes from the
card in between, so that the draws behind are not in the queue yet. Modules that `spirv-opt -O` made smaller by a quarter took as long.

## Textures that take much

- **Images with holes.** A texture that has 16 MiB or more without memory of the guest gets the card's memory only for the blocks
  that have the guest's and are not all zeros. The rest reads as zeros. A card that does not promise that has one block of zeros
  for all of them. Where the card cannot have such an image, all of it gets memory, or reads as zeros when it is too large.
- **ASTC** is decoded by a program on the card, as desktop cards cannot read it. The decoder is Lichii's with two corrections, for
  weights of 4 and 5 bits and for the bits behind the last colour. Mesa's decoder has the same values with them, within 1.
- **ASTC that takes much** becomes BC7, which takes a quarter: from 1 MiB of pixels in the first level on, a guess. The program for
  that is our own. It writes mode 6 only, two ends with 16 steps between them, so blocks with more than two colours lose most.
  Lichii makes BC3 of all ASTC on cards with less than 20 GiB. `replay --textures exact` keeps the pixels.
- **Old images.** When images and buffers have half of the card's memory, images that no picture used for 25 pictures go, the
  oldest first, and from three quarters on those of 10. What only the card has is written to the guest's memory before.

## Compared with Lichii

`nx2emu-dev replay TRACE --frames FOLDER [--card NAME]` writes the pictures of a recording. With `--steps PICTURE` it also prints
what each draw, clear and launch before that picture used, and writes the first colour target after each.

The references are Lichii's replays without the two filters that it puts over pictures (FXAA and ScaleForce).

| Recording | llvmpipe | Arc A750 |
|---|---|---|
| `sample`, `draws` and `uploads`, made by Lichii | 4 of 4 pictures each are the same | the same |
| Loading map of Mario Kart World | not run | 0 of 30 are the same |
| A race of Mario Kart World | not run | 0 of 30 are the same |

- The A750 needs `INTEL_DEBUG=nofc` for this. Mesa's fast clears change a target's colours by one step of 255.
- In the loading map a colour's part differs by 2.3 of 255 on average. Nearly all of it is ASTC, which Lichii packs again as BC3 and
  we as BC7. With all of it packed as BC3, and with Lichii's decoder without our two corrections, 98% of the pixels are the same and
  the average is 0.03. The rest is not explained. From the pixels that ASTC has without packing, BC7 is 1.1 away and BC3 2.4.
- In the race a colour's part differs by 3.3 of 255 on average over the 30 pictures. How much of it is ASTC is not known: its exact
  pixels do not fit in the A750's memory. One draw with a mesh program is left out in each picture.
- **Lichii's pictures of the race are no reference for baked light on a card of 8 GB.** Its log says that it leaves out the BC6H array of
  8192 x 8192 x 68 for want of memory, and keeps only levels 4 and up of the two ASTC arrays beside it. We draw all three. The parts of the road that use them are
  darker in Lichii's picture, with a step in brightness at an edge between two parts, where ours has none.

## Not there yet

Each of these has a line in the log when it is first needed.

- Mesh programs with textures on Intel's cards with Mesa before 25.1, or with points whose pixel program reads the place inside of them, on Intel's cards with any Mesa.
- Tessellation, geometry programs, and queries other than payloads and the time.
- Textures that are buffers, have one dimension or several samples, or have formats without a counterpart here (ETC2 and A1B5G5R5 among them).
  Arrays of textures in one binding, and ASTC blocks with colours of more than 8 bits.
- A draw that writes a target which it also uses as an image without a sampler, or one with holes.
- The alpha test, the depth bounds test, logic operations, stipples and alpha to coverage.
- Targets with several samples in a pixel, and volumes of depths.
- More than one layer in a picture.
- The size of points, and the limit of the index buffer.

One thing is not noticed: a program that chooses another viewport than the first.

## Tests

`cargo test -p nx2-vk` runs each test on every card that fits, llvmpipe included, and prints their names with
`-- --nocapture`. It needs the validation layer (`vulkan-validationlayers` on Debian) and fails without it. A message of the
layer fails a test, also one about barriers or about something that was not destroyed. The expected pixels and bytes are
computed in the tests, without the renderer's tables.

The shaders are in `crates/nx2-vk/shaders`. `build.sh` there makes the `.spv` files with glslangValidator, and
`build.sh --check` compares them.
