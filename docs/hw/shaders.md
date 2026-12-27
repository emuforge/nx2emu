# Shader instructions

The Switch 2 graphics processor runs 128-bit shader instructions (NVIDIA Ampere / shader model 86,
alongside Maxwell-compatible encodings). nx2emu has two safe-Rust (`#![forbid(unsafe_code)]`)
shader crates:

- **`crates/nx2-shader-recompiler` (active production recompiler):** a 1:1 safe-Rust port of Lichii's
  Maxwell and Ampere shader recompiler wired directly into `crates/nx2-render`. It covers both
  Maxwell (`frontend/maxwell/`) and Switch 2 Ampere (`frontend/ampere/`) front-end decoders, SSA
  IR construction (Braun et al. 2013) and optimization passes (`ir_opt/`: constant propagation,
  dead-code elimination, identity removal, texture pass, global-memory-to-storage-buffer pass,
  shared-memory bounds, conditional barrier lowering, warp shared ordering, FP64/FP16/INT64
  lowering, layer/position/rescaling/dual-vertex/geometry-compaction passes, vendor workarounds,
  and structural IR verification), and a Sirit-style SPIR-V emitter (`backend/sirit.rs` and
  `backend/spirv/`) supporting compute, vertex, tessellation, geometry, task, mesh, and fragment
  stages.
- **`crates/nx2-shader` (ISA table, disassembler, assembler, and reference translator):** a
  clean-sheet SM86 128-bit instruction table (`nx2_shader::isa`) verified against Mesa NAK's
  encoder, plus an earlier IR and SPIR-V translator (`nx2_shader::translate`) used by `crates/nx2-vk`
  and its randomized device shader tests.

The sections below document the SM86 128-bit instruction format, program headers, task/mesh
execution model, and the `nx2-shader` ISA table and test suite.

## An instruction

| Bits | What |
|---|---|
| 0 to 11 | The opcode. For arithmetic, 9 bits of it and then 3 for the form |
| 12 to 15 | The guard: the predicate that has to hold, and whether it is inverted. 7 always holds |
| 16 to 104 | Operands and modifiers |
| 105 to 108 | Cycles before the next instruction |
| 109 | Cleared by compilers to say that another thread should run |
| 110 to 112, 113 to 115 | The scoreboard for the result, and the one for the sources. 7 is none |
| 116 to 121 | The scoreboards to wait for |
| 122 to 125 | Source registers that stay in the operand cache |

Arithmetic has up to three sources: A in bits 24 to 31, one in bits 32 to 63, and one in bits 64 to 71. The form says
which of B and C is in the wide place, and what it is there:

| Form | Bits 32 to 63 | Bits 64 to 71 |
|---|---|---|
| 1 | B, a register | C |
| 2 | C, a number of 32 bits | B |
| 3 | C, in a constant buffer | B |
| 4 | B, a number of 32 bits | C |
| 5 | B, in a constant buffer | C |
| 6 | B, a uniform register | C |
| 7 | C, a uniform register | B |

A constant buffer is named by 5 bits, or, with bit 91 set, by two uniform registers that hold its descriptor.
Instructions on uniform registers have forms 1, 2 and 4, and bit 91 is always set.

## The table

`table.rs` has an entry for each instruction, with the place, the kind and the names of each field. The decoder, the
text and the assembler use only this table.

- An opcode that is not there is an error with all its bits.
- A bit that no field covers, and a value that has no known name, is an error with the instruction's name and
  those bits.
- Some fields are known to exist and their meaning is not. They are printed, and `Instruction::unexplained` gives them.

The text prints every field:

```text
@!P2 IADD3.X R1, P0, PT, -R2, c[0x3][0x1c], R4, P1, !PT; stall=0x5 wr=0x1 wait=0x3
```

A number with a name in front of it, such as `mask=0xf`, is left out when it is zero. `place=c` says that a second
source is in C's place, for instructions where both places are possible. The names follow NAK's and NVIDIA's own
where those are known.

## How it is checked

The places come from [NAK](https://gitlab.freedesktop.org/mesa/mesa), Mesa's compiler for these processors, and from
Lichii for what NAK does not have. `crates/nx2-shader/tests/isa/nak.sh` builds NAK's own encoder and has it encode random
instructions. For each of them, our text must be what the instruction means in NAK, and our assembler must give NAK's
bits. The repository has 4 lines for each opcode that this reaches.

This reaches 323 opcodes. What it does not reach rests on Lichii alone, or on the pattern of the other forms: `FSEL`,
`F2IP`, `I2FP`, `IMAD.HI`, `P2R`, `R2P`, `CSMTEST`, `UP2UR`, `BRX`, `CALL.REL`, `RET.REL`, `LEPC`, `LDGSTS`, `LDGDEPBAR`,
`ERRBAR`, `DEPBAR`, `BPT`, texture instructions whose handle is in a uniform register, and image instructions whose
handle is in a constant buffer. The same is true of some fields of instructions that it does reach, among them the carry of
`IMAD`, `RELU` and `BF16` of the half precision instructions, and the scale of `FMUL`.

## The translation

| Step | File | What it does |
|---|---|---|
| Lift | `lift.rs`, `lift/` | Follows branches from the entry, and turns registers and predicates into values that are written once |
| Pointers | `pointers.rs` | Follows each global address back to one pointer in a constant buffer. That pointer names a storage buffer |
| Structure | `structure.rs` | Turns blocks and branches into nested ifs, loops and exits, along dominators |
| Write | `spirv.rs` | Writes SPIR-V 1.3 |

- **Guards.** A register that is written under a guard becomes a choice between the new and the old value. A load or a
  store under a guard becomes a branch, as its address may not be valid otherwise.
- **Structure.** What a loop leads to stands behind the loop, so that invocations meet there again. A jump out of several
  constructs sets a variable, and each construct on the way passes it on.
- **One way back in each loop.** Only the end of a loop's body goes to its continue block. A way back from inside an `if`
  leaves a switch around the body, and gets to that end. This is for all devices, and it avoids a fault in Mesa's compiler for
  Intel: `fs_nir_emit_loop` merges an exit at the end of a loop into the loop's `while` instruction and does not look for
  a `continue`. Invocations that continued then leave the loop. It was seen in Mesa 25.0.7 on an Arc A750. Other versions were not
  looked at. The test `two_loops` is the smallest program that shows it.
- **What that costs.** The driver makes the switch a loop of one round. Of 1,140 random programs with nested loops, 782 have such a
  way back, and on the A750 they take 10% more instructions, and 34% at most. The others are the same as without the rule.
- **Control flow without structure,** which is a loop with several entries, runs as a loop with a switch over all
  blocks. That is slow. `Translation::unstructured_blocks` says how many blocks run like that.
- **Calls and tables.** A call is a jump, and not every one has a return. A return goes to the offset that its register holds, so the
  registers that returns read are followed from where they are written, also through copies, and a function is translated again for each place that it returns to.
  Each return is then proven to go there. The targets of `BRX` are read from its table in a constant buffer, so the table is part of what a translation rests on.
- **Atomics.** 32-bit integers, and float additions through a loop of compare and exchange. Increment, decrement and float addition have no
  counterpart that every host has.
- **Half floats and directed rounding.** Integer and 32-bit float instructions do both, so no host needs 16-bit floats. A half result is rounded once.
- **Denormals.** The console's instructions each say whether they flush denormals, and a host has one mode for a module. The mode flushes when all
  float instructions do, or when nobody can see that the others do it too (`denormals.rs`): their sources are never denormals, and
  their results are none either or only go to what flushes them. Elsewhere, or where the host has no such mode, integer instructions flush, which takes about four for each result and each source that can be a denormal.
- **`MUFU` and denormals.** Nothing here shows what the console does with a denormal in `MUFU`. It flushes them where the program's other instructions do,
  which is a guess. An input that the host interpolates counts as no denormal, as the interpolation is not exact.
- **Sines and cosines.** Programs round towards zero when they turn an angle into turns for `MUFU.SIN` and `MUFU.COS`. A product or sum that only
  those read is rounded to the nearest: the host turns it into its own unit first, which costs more than the last bit.
- **Exact floats or fast ones.** All of this holds with `HostProfile::exact_floats`, which the tests use. The renderer does
  without: directed rounding is rounding to the nearest, and in a program where one instruction flushes, all do.
- **Constant buffers with a computed offset.** Where the offset is a multiple of 16 and a number, the four words of a row are found in the same
  way, so that the driver reads them together. The end is checked only where the largest offset that is possible lies behind it (`numbers.rs`).
  The same goes for shared and local memory.
- **Rounding towards zero.** A product of an instruction that flushes denormals goes one float back when the nearest is too far from zero. That
  takes 13 instructions, and the module's mode can flush them.
- **Offsets in storage buffers.** The start of a binding is the pointer rounded down to the host's alignment, and the
  program adds the rest.

### Lanes

The console runs 32 lanes together, and programs can see that: `VOTE`, `SHFL`, the lane's number and its masks.

- **Compute** programs with such instructions set `Translation::needs_subgroup32`. The host has to run them with a required subgroup size of 32 and
  full subgroups. The lane's number is then the host's. Vulkan does not promise in which order invocations get their numbers. On the A750 it is the
  order of the local index, which the test compares.
- **Lanes in fours.** Where all that lanes do together is to read from the lane with their number xor 1, 2 or 3 (`SHFL.BFLY`), any group of four lanes or
  more gives the same, and `needs_subgroup32` is not set. No host with smaller groups is known here, and nothing checks for one.
- **Vertex and pixel shaders** cannot have a required size: the A750 only takes one for compute. So `VOTE`, the lane's number and its masks are errors
  there, which name the instruction. In a pixel shader, `SHFL` inside of its quad and `FSWZADD` are right for any size, and are translated.
- `BRA.DIV` and `BRA.CONV` are errors in all stages.
- **Barriers that some lanes miss.** `BAR` waits for the lanes that still run. A host's barrier waits for all of a workgroup, and Vulkan wants all to
  come to the same instruction. On the A750 it is not enough that lanes that have ended wait in a loop of their own: that hung, probably because its EUs run in pairs that share
  one instruction pointer. So a program whose lanes can go different ways around a barrier (`together.rs`) is split at its barriers (`meeting.rs`). A loop runs each lane's next part, and
  all lanes meet behind it until none has a part left. This takes one word of shared memory more than the program asks for. The test
  is `lanes_that_end_early`.

### Vertex and pixel shaders

The program header says what a stage uses: which inputs are interpolated and how, which components of which colours are written, and whether
there are a depth and a sample mask. A pixel shader leaves these in registers from R0 on, four for each colour that it has. Then come the
sample mask and the depth.

| Place | What | Vertex | Pixel |
|---|---|---|---|
| 0x6c | Point size | out | |
| 0x70 to 0x7c | Position | out | in |
| 0x80 to 0x27c | 32 inputs or outputs of 4 components | in, out | in |
| 0x2f8, 0x2fc | Instance, vertex | in | |
| 0x3fc | All bits set on the front face | | in |

- **Each component is a variable of its own,** with a location and a component. `Translation::inputs` and `outputs` have a bit for each. The host's
  state has to say what vertex attributes and colours hold (`Environment::attribute` and `target`), as Vulkan wants the same kind on both sides.
- **`IPA` gives an input that is interpolated in space divided by w,** and the program multiplies it by w, from `IPA` of 0x7c. Hosts do both, so the translation multiplies by the 1/w that the host has for the position. Where the program takes that out again, the host's input stands for the whole.
- **Instances** count from 0 in each draw, and vertices from the draw's first one, as in Lichii. The host needs `shaderDrawParameters`.
- **One way for each location.** An input whose components are interpolated in several ways is an error. llvmpipe takes one way for a whole location.
- **`KILL`** makes the pixel a helper: it is not drawn, and its neighbours still get values from it.
- **The row of a table of shading rates** (0x5c) that a vertex shader writes is left out, as in Lichii. NAK has its name. Hosts then shade each pixel.
- **`KillsPixels`** in the header: by NVIDIA's document, `KILL` does nothing and raises an error where it is not set. The translation does not look
  at it, nor does Lichii.
- **`MrtEnable`** in the header: by the same document, where it is not set, the first colour goes to all targets that are on. Neither does that.
- The position and depth are handed on as they are. What the console's viewport and depth range do to them belongs to the pipeline's state.

### Textures

`TEX`, `TLD`, `TLD4` and `TXQ` read textures of one, two and three dimensions, cubes, and arrays of all but the third kind. The handle has to come straight from
a known place in a constant buffer: in the instruction, or through a register. That place names the resource (`Resource::Texture`), and a
translation does not depend on the handle's value if `Environment::texture_in` is answered without it.

The operands are one list. The first group stands in A, and the second in B:

| Group | Operands, in this order, each if it applies |
|---|---|
| 1 | The layer, as a whole number, then the coordinates |
| 2 | The handle, the level or what is added to it, the offsets, what a depth is compared with |

With `SCR`, a list of up to four is halved between A and B instead, and A has the larger half. Offsets are packed, with 4 bits for each axis, and 8 for `TLD4`. Of
the results, the first two go to one place, and the others to another.

- **The kind of a texture is the instruction's,** also where the handle names another, as a host can look at a texture in several ways. `TXQ`
  does not say a kind, so there it is the bound one.
- **The level** of `TEX` comes from the neighbouring pixels, with or without a bias, or from the instruction. Other stages than the pixel stage need a level.
- **Offsets** go to the host as they are when they are known numbers. Others are added to the coordinates: to a texel's numbers for `TLD`, and divided by the size
  of the first level for `TEX` with `LZ`. For `TLD4`, and for a sample at another level, they are refused.

### What this rests on

| | NVIDIA's document | NAK | Lichii |
|---|---|---|---|
| Header: places of all fields, kinds of interpolation, colours, depth and mask | yes | yes, the same | yes, the same |
| Header: what `MrtEnable` and `KillsPixels` do | yes | sets them | ignores them |
| Order of the registers with colours, mask and depth | | yes | yes, the same |
| `ALD`, `AST`: fields and places of attributes | | yes | yes, the same |
| `IPA`: fields, and the division by w | | yes | yes, the same |
| `IPA.SC` | | a name, `State` | not translated |
| Order of a texture's operands | | yes | yes, the same |
| `SCR` | | yes, halves a list that is all in the first group | yes, halves any list of up to four |
| `TXQ`: order of the results | | yes, the levels are the fourth | not compared |
| Order of the four texels of `TLD4` | | the host's | the host's |
| Numbers of instances and vertices | | yes for the places | yes |

The document is NVIDIA's [Shader Program Header](https://download.nvidia.com/open-gpu-doc/Shader-Program-Header/1/Shader-Program-Header.html), of an older
generation. NAK is at commit `f725b21c` of Mesa.

## What a renderer sees

**Bindings.** `Translation::resources` lists what a program uses. The place in the list is the binding number, and the set is what the caller gives to
`translate`. Stages of one pipeline need different sets, as each counts its bindings from 0. Each binding has one descriptor.

| Resource | Descriptor | What to bind |
|---|---|---|
| `ConstantBuffer { bank, size }` | Uniform buffer, an array of `uvec4` | The stage's bank, `size` bytes of it. With a computed offset, the size is 64 KiB, and the end of a smaller bank needs `robustBufferAccess` or a copy |
| `StorageBuffer { bank, offset, written }` | Storage buffer of words | The memory at the 64-bit pointer in that bank, from its address rounded down to `HostProfile::storage_alignment` |
| `Texture { bank, offset, .. }` | Combined image and sampler | What the handle at that place names |
| `Image { bank, offset, .. }` | Storage image | The same, without a sampler. A program with atomics needs a view with the format `R32_UINT` or `R32_SINT` |

**Inputs and outputs.** Attribute `0x80 + 16 * n + 4 * c` is component `c` of location `n`, in both stages. Every component is a scalar variable with a `Component`
decoration. A pixel shader's colour `n` is location `n`. A component that the program before does not write is 0, and 1 for `w`, after Lichii: the pixel program asks `Environment::is_written`, and
an output that a vertex program may leave out starts with that value. `Translation::inputs` and `outputs` have bit `4 * n + c` for each one that is used; the position is not in
them.

**The entry point** is `main`. There are no specialization constants, and push constants only for meshes by address.

**`Environment`.** `header` is the 32 words in front of the program and `instruction(0)` is the first one behind them. `constant` gives a bank's word at the time of the draw: it is
asked for branch tables, and for handles when `texture_in` is not answered. Every answer belongs to the key of a stored translation. `attribute` and `target`
have to match the formats of the pipeline.

**`HostProfile`.** What is used today is `subgroup32`, `formatless_reads`, the three float controls, `exact_floats`, `storage_alignment` and `meshes_by_address`. The others may stay at their defaults.

**Task and mesh programs** need `VK_EXT_mesh_shader` with `taskShader` and `meshShader`, and SPIR-V 1.4, so Vulkan 1.2 or `VK_KHR_spirv_1_4`.

- `SET_MESH_CONTROL` (word 0x453, bit 0) says that a draw has them. Slot 1 has the task program and slot 3 the mesh program, or slot 1 the mesh program when slot 3 is off.
- `Environment::mesh` gives words 0x454 to 0x456. `primitive_header` gives the 32 words that the geometry slot points to when it is on. There is no program behind them.
- A draw of `n` vertices is `vkCmdDrawMeshTasksEXT(n, 1, 1)`. The pipeline has no vertex input and no input assembly.
- `Translation::primitive_outputs` are those of `outputs` that belong to a whole primitive. The pixel program of the pipeline has to answer `is_of_primitive` with true for
  their locations, and this belongs to its key.
- With `needs_subgroup32` the stage needs a required subgroup size of 32, as a compute stage does. The device says in `requiredSubgroupSizeStages` whether it can.

- **On Intel, Mesa before 25.1 loses the descriptor sets of these stages.** Every buffer reads as 0, also from GLSL, and also a pushed one: the set's address comes
  as `load_push_constant`, where `brw_compile_mesh.cpp` handles `load_uniform` only. By the source, textures have the same fault, and 24.2.8 has it too. Seen with
  25.0.7 on an Arc A750, and right with 26.1.6. The way around it is `HostProfile::meshes_by_address`.

**Meshes by address.** With `HostProfile::meshes_by_address`, task and mesh programs have no descriptors, and `Translation::first_row` is set. It needs `bufferDeviceAddress`.
Ask the driver whether to use it: `driverID` is `INTEL_OPEN_SOURCE_MESA` and `driverVersion` is below 25.1.0. The same modules are right on the A750 with 26.1.6 and on llvmpipe, so
mistaking the version does no harm there.

- Each draw has a table in a buffer, at a multiple of 16. Row `first_row + n` is for `resources[n]`: the address that the descriptor would start at, as two words with the lower one first, the size
  in bytes, and 0. Mesh programs have the rows from 0 on, and task programs those from 64 on.
- The pipeline's layout has 32 bytes of push constants for the task and the mesh stage, of those that the pipeline has. Words 0 and 1 are the table's address, and words 2 and 3 are the same
  address again. The others are 0. That driver hands on the pushed words two places further than they belong, and the program reads words 2 and 3, so it finds the address either way.
- The size is the real one. Behind it a read gives 0, and a write does nothing, as the program compares by itself. A constant buffer needs 16 bytes at least; give one that is not bound 16 bytes of 0.
- The buffers' memory needs `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`, and the buffers `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`. Barriers and lifetimes are as for descriptors.
- A program with a texture or an image is refused.
- The set of the stage is empty.

**What the state adds to a program,** as `Environment` answers. All of it belongs to the pipeline's key. After Lichii.

- `times_w` and `undoes_w`: inputs in proportion on the screen (3 in the header's two bits of a component) can go through the host's interpolation in space. The vertex program
  writes those outputs times the position's w, and the pixel program multiplies them by the 1/w that the host has for the position.
  Both stages have to say it, and then the host's `NoPerspective` is not used.
- `alpha_test`: the first colour's alpha is compared at the program's end, and a pixel that fails is not drawn. A target of whole numbers has no such test.
- `has_two_sources`: colours 0 and 1 are both at location 0, with the indices 0 and 1. A component that is not written is 0, or 1 for the alpha.
- `point_size`: the size of a point in a vertex or mesh program that writes none.
- `is_y_negated`: special register 0x12 is -1.0, and otherwise 1.0.
- `tests_early`: depth and stencil are tested before the pixel program.

**Left to the pipeline's state,** as the program's position is handed on unchanged:

- The console can have depths from -w to w, where Vulkan has 0 to w. `VK_EXT_depth_clip_control` is one way, and both test devices have it.
- The direction of y, through a viewport with a negative height, and with it which side is the front.
- The place inside of a point is `PointCoord`, whose y is 0 at the top, as with bit 2 of `SET_POINT_SPRITE_SELECT` (0x581) set. Without it y counts from the bottom.

## Task and mesh programs

What is known is from Lichii. The registers are in NVIDIA's class C797.

A task program writes a buffer that its mesh workgroups read, and a mesh program writes one that the rasterizer reads. Both use `ISBERD` and `ISBEWR`, whose
address is a register and an offset in bytes. `SKEW` changes nothing that is known.

| Access | In a task program | In a mesh program |
|---|---|---|
| `ISBERD.B32.ATTR` | The workgroup's number | At 0 the workgroup's number, elsewhere the task program's buffer |
| `ISBERD.B32.ATTR.O` | Its own buffer | Its own lines |
| `ISBEWR.B32.ATTR.O` | Its own buffer. Word 1 is the number of mesh workgroups | Its own lines |
| `ISBEWR.B32.MAP.O` at 3 | | The number of primitives |
| `ISBEWR.U8.MAP.O` from 4 on | | The vertices of each primitive, a byte each |

Vertices are in groups of 32. A group has a line of 32 words for each attribute that the header's output map has, in the order of the map, and the word in a line is
the vertex. Behind all vertices, primitives have the same with the other header.

| Register | Bits | What |
|---|---|---|
| `SET_MESH_SHADER_A` 0x454 | 0 to 3 | 0 points, 1 lines, 4 triangles |
| | 4 to 12 | Vertices of a workgroup, at most |
| | 13 to 22 | Primitives of a workgroup, at most |
| `SET_MESH_SHADER_B` 0x455 | 20 to 25 | Lanes of a mesh workgroup |
| `SET_MESH_INIT_SHADER` 0x456 | 0 to 5 | Lanes of a task workgroup |
| | 12 to 20, 22 to 30 | Lines of 128 bytes in the task program's buffer, and those that are handed on. The larger one counts here |

**The slots of the programs.** With bit 0 of `SET_MESH_CONTROL` (0x453), the slots that belong to vertices, tessellation and geometry otherwise mean something else:

| Slot | What |
|---|---|
| 1 | The task program, or the mesh program when slot 3 is off |
| 3 | The mesh program behind a task program |
| 4 | No program, but a header alone: what the mesh program writes for whole primitives |
| 5 | The pixel program, as in any draw |

A draw of vertices then is a draw of workgroups: their number is `count`, of the task program when there is one. The renderer refuses one whose `first` is not 0, as
what it means is not known (Lichii passes over it). `crates/nx2-vk/src/mesh.rs` reads this. A pixel program has to be told which of its inputs belong to whole
primitives (`Environment::is_of_primitive`), and the renderer takes them from the mesh program's `Translation::primitive_outputs`.

In Vulkan, the program becomes a function. `main` calls it, waits for all lanes, and copies what they left to the outputs. So a lane that ends early takes part in the
copy. A primitive with a vertex that is not there is culled, as in Lichii. A location that both headers have belongs to the primitive.

## The test on a device

`eval.rs` runs the intermediate form in plain Rust. `crates/nx2-vk/tests/shaders.rs` makes random programs, runs them there
and on a Vulkan device, and compares what they write. Integers, additions, products, comparisons and conversions have to
be the same bit for bit, except that one NaN is as good as another, and -0 as 0. For functions that the hardware approximates,
the limit is the Vulkan specification's. Programs that count lanes are compared only where the device can run 32 together.

Vertex and pixel shaders, and textures, are drawn to small images. The evaluator does not run them: the test works out
each pixel by itself. That shows what the host does with a translation. It does not show that instructions were read rightly.

Task and mesh programs are run by the evaluator. The test draws what it leaves with a plain rasterizer, and compares each pixel (`tests/shaders/mesh.rs`).

For that there is Lichii's synthetic trace of draws (`tests/shaders/lichii.rs`). Its authors wrote a vertex and a pixel shader for it. The test draws the
trace's 1,200 rectangles with our translations and compares four pictures with Lichii's replays. It proves `ALD` and `AST` with several components, `FMUL` and
`FADD` with a constant, `MOV`, `EXIT`, the position, one attribute, and the first colour. It says nothing about `IPA`, textures, depth, `KILL` or branches. Lichii's
replays go through its filters, so pixels are compared exactly where all around them are the same, and elsewhere within the range of their
neighbours. The trace is not in the repository, and without it the test says that it was skipped.

**Mesa's compiler for Intel crashes** on a pipeline with a mesh program and a pixel program that reads `PointCoord`, in 25.0.7 and 26.1.6. With a vertex program it does not.

**Two faults of Mesa's compilers are not avoided.** Seen in Mesa 25.0.7, and shown in both cases by a second module that means the same.

- For `!(a & b)`, `!(a | b)` and `!(a ^ b)` the compiler for Intel leaves out the inner operation and reads `a` and `b` again where the `!` stands (`nir_op_inot` in
  `brw_fs_nir.cpp`). If one of them was given a new value in between, it takes the new one. Two of 14,500 programs of `calls_and_tables` were wrong by it on an Arc A750, and
  none on llvmpipe. To see it: `NX2_SHADER_SEED=700000 NX2_SHADER_FIRST=174 NX2_SHADER_ROUNDS=1`.
- `c ? -1.0 : 0.0` becomes `-(c ? 1.0 : 0.0)`, which gives -0.0 for 0.0. The rule is in `nir_opt_algebraic.py`, and finds its numbers by their value, so that 0.0 counts as
  -0.0. It is used on any choice between these bits, also when the program only copies them, and all Mesa drivers share it. It matters only where a program looks at the sign
  of a zero, or divides by it. `minus_one_or_nothing` is the smallest program that shows it.

When a random program differs on such a driver, the test runs it again, said otherwise: 1.0, -1.0, -0.0 and each `!` go through values that the compiler cannot know. If that one is right,
the program is counted as a fault of the compiler and not as different.

llvmpipe takes `-0 + 0` as -0, though it says that it keeps the signs of zeros. The test counts those there, and lets them through on no other driver.

llvmpipe draws nothing when a mesh program writes its position by components, also from GLSL. So the position is written as a whole.

On llvmpipe (Mesa 25.0.7, LLVM 19.1.7), inputs that are interpolated on the screen are NaN in some pixels, and
the test counts those and does not compare them. The cause is not known. The same modules are right on an Arc A750.

A program that does not end in 20 seconds stops the test, with its number. llvmpipe's compiler does that now and then.

That shows that a translation does what the intermediate form says. It does not show that an instruction was read
rightly. What instructions do is from NAK's constant folding where it has it (`ir.rs`), and else from Lichii.

Guesses:

- `F2I` of NaN is 0, as in Lichii.
- Of -0 and 0, `FMNMX` takes -0 as the smaller one. Hosts do not promise that.
- Registers that a program reads before it writes them are 0.
- `FMUL` scales the first factor, as in Lichii. The product could also be scaled last. The two differ only at the ends of what a float can hold.
- `FFMA` that does not round to the nearest can be one float off where the product is below about 2^-102, or too large for a float by itself.
- `UP2UR` puts the predicates into its register operand as `P2R` does. Lichii has it only with `URZ` there.
- Atomics on an image declare the format `R32ui` or `R32i`, by the kind of the bound texture. A texture of another size of texel would need a view of its own.
- `SUST.P` with fewer than four components writes 0 to the others. For formats that lack them it makes no difference.

## Missing (in `nx2-shader`)

The limitations below apply to the earlier clean-sheet translator in `crates/nx2-shader`. The
active production recompiler `crates/nx2-shader-recompiler` supports tessellation, geometry, full
task/mesh, FP64/FP16/INT64 lowering, and the broader Maxwell/Ampere instruction set ported from
Lichii.

- Tessellation and geometry stages.
- Of task and mesh programs: more than 256 vertices or primitives, clip distances, the regions `PATCH` and `PRIM`, bytes of attributes, and reading its own lines with `SKEW`.
- Of vertex and pixel shaders: attributes at a place from a register, clip distances, layer and viewport, `IPA.OFFSET`, `IPA.SC` and `PIXLD`.
- What a pixel shader reads and the vertex shader did not write. The console may have a fixed value there; hosts have none.
- Of textures: buffers, several samples, a least level (`LC`), `TXD`, `TMML` of an array, offsets that are not known numbers in `TLD4` and at other levels than the first, a handle that is put together
  from two or comes from an array, and what `TXQ` gives for an axis that the texture does not have.
- Of images: raw access (`SULD.D`, `SUST.D`), atomics with byte addresses, with floats, or that compare, `INC` and `DEC`, and stores that leave out a component before one that they have.
- 64-bit floats. The A750 has none, so they need integer instructions.
- The scale of `FMUL` with a rounding other than to the nearest, `F2I` to 16 bits with a sign, and `F2FP.MERGE_C`.
- Atomics of 64 bits and of pairs of halves, `MATCH.ANY`, and `BRA.DIV` and `BRA.CONV`.
- A global address that can come from several pointers, and a constant buffer that a uniform register names.
- The ray tracing instructions.
- Jumps and calls to an absolute address.
- What the unexplained fields do.
- Lichii and NAK do not agree on two memory orders. NAK has 0 as weak and 4 as constant, Lichii has them the other way
  round. The table follows NAK.
