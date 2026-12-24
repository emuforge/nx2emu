# The graphics card

How `crates/nx2-vk` uses the host's card. What the 3D engine's registers mean is in NVIDIA's public class headers
(open-gpu-doc), and the base is Lichii's `video_core`.

## Which card

It needs Vulkan 1.3 with timeline semaphores, synchronization2 and dynamic rendering, one queue for graphics and compute,
images of 16384 x 16384 and 2048 layers, and 8 colour targets. A card that lacks something is refused, and the message
names what is missing. `Options::card` takes a part of a name. Without it, a card of its own comes before one inside of the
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
- Data in a command list and payloads change the card's copy in order with the commands.

## Not there yet

Each of these has a line in the log when it is first needed.

- Draws, compute work, textures, copies on the card, and queries other than payloads.
- Loading a target from guest memory, writing one back, and carrying content over when memory is used in another shape. A
  target notices when another one was drawn over its bytes, but for overlaps that only the gaps between blocks make.
- Targets with several samples in a pixel, and volumes of depths.
- More than one layer in a picture, and a picture that only guest memory has.

## Tests

`cargo test -p nx2-vk` runs each test on every card that fits, llvmpipe included, and prints their names with
`-- --nocapture`. It needs the validation layer (`vulkan-validationlayers` on Debian) and fails without it. A message of the
layer fails a test, also one about barriers or about something that was not destroyed. The expected pixels and bytes are
computed in the tests, without the renderer's tables.

The shaders are in `crates/nx2-vk/shaders`. `build.sh` there makes the `.spv` files with glslangValidator, and
`build.sh --check` compares them.
