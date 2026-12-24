# The graphics card

How `crates/nx2-vk` uses the host's card. What the 3D engine's registers mean is in NVIDIA's public class headers
(open-gpu-doc), and the base is Lichii's `video_core`.

## Which card

It needs Vulkan 1.3 with timeline semaphores, synchronization2 and dynamic rendering, one queue for graphics and compute,
images of 16384 x 16384 and 2048 layers, and 8 colour targets. A card that lacks something is refused, and the message
names what is missing. Six extensions are needed, too: `VK_EXT_depth_clip_control`, `VK_EXT_extended_dynamic_state3`,
`VK_EXT_primitive_topology_list_restart`, `VK_EXT_provoking_vertex`, `VK_EXT_vertex_attribute_divisor` and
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
- The time in a report is taken when the card is done with the work before it, in nanoseconds. The unit is Lichii's reading.

**Blocks.** Pixels lie in GOBs of 512 bytes, 8 rows of 64 bytes, and these in blocks (`tiles.rs`). From the top, the 9 bits
of a place in a GOB are x5 y2 x4 y1 y0 x3 x2 x1 x0. On the first Switch x4 and y1 are the other way round.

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

Guesses: an attribute without a buffer is (0, 0, 0, 1), and the constant part of the depth bias is halved, which is Lichii's
reading.

## Compared with Lichii

`cargo run -p nx2-vk --example replay -- TRACE FOLDER [CARD]` writes the pictures of a recording. Lichii's replays put two filters over
theirs (FXAA and ScaleForce). `EDEN_NX2_FRAME_DUMP` gives its targets without them, for frames that draw something, but not for the first
one. These are the pixels that differ in Lichii's three synthetic recordings, of 36,864, by its dump of frames 1 to 3:

| Recording | llvmpipe | Arc A750 |
|---|---|---|
| `sample` (clears; frame 2 has no dump) | 0, 0 | 0, 0 |
| `draws` | 0, 0, 0 | 6,108, 4,297, 4,860 |
| `uploads` | 0, 0, 0 | 7,936, 6,753, 6,945 |

On the A750 each difference is one step of 255. In `draws`, Lichii's value is always the lower one, and ours is closer to what
both have on llvmpipe. Why Lichii's is lower there is not known. The two pictures of `sample` that the processor wrote are the
same as the formula they were made with.

## Not there yet

Each of these has a line in the log when it is first needed.

- Textures and storage buffers in programs, compute work, mesh shaders, tessellation, geometry programs, copies on the card, and queries
  other than payloads and the time.
- The alpha test, the depth bounds test, logic operations, stipples and alpha to coverage.
- Loading a target with a stencil or with 24 bits of depth, and one in several pieces of memory.
- Writing a target back, and carrying content over when memory is used in another shape. A target notices when another one was
  drawn over its bytes, and a draw when it reads memory where a target was drawn.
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
