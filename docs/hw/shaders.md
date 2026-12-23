# Shader instructions

The graphics processor runs programs of 128-bit instructions, of the generation that NVIDIA calls shader model 86.
`nx2_shader::isa` reads them, prints them and makes them from text. `nx2_shader::translate` makes SPIR-V of compute
programs that use integers, 32-bit floats, branches, constant buffers and global memory.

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
| Lift | `lift.rs` | Follows branches from the entry, and turns registers and predicates into values that are written once |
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
- **Denormals.** When all float instructions of a program flush, the module's mode does it. When they differ, or the host
  has no such mode, integer instructions do it.
- **Offsets in storage buffers.** The start of a binding is the pointer rounded down to the host's alignment, and the
  program adds the rest.

`eval.rs` runs the intermediate form in plain Rust. `crates/nx2-vk/tests/shaders.rs` makes random programs, runs them there
and on a Vulkan device, and compares what they write. Integers, additions, products, comparisons and conversions have to
be the same bit for bit, except that one NaN is as good as another, and -0 as 0. For functions that the hardware approximates,
the limit is the Vulkan specification's.

That shows that a translation does what the intermediate form says. It does not show that an instruction was read
rightly. What instructions do is from NAK's constant folding where it has it (`ir.rs`), and else from Lichii.

Guesses:

- `F2I` of NaN is 0, as in Lichii.
- Of -0 and 0, `FMNMX` takes -0 as the smaller one. Hosts do not promise that.
- Registers that a program reads before it writes them are 0.

## Missing

- All stages but compute, textures, images, attributes, shared and local memory, atomics, barriers, and what compares or
  exchanges values between lanes.
- `CALL.REL`, `RET.REL` and `BRX`.
- Floats of 16 and 64 bits, arithmetic that does not round to the nearest, and the scale of `FMUL`.
- A global address that can come from several pointers, and a constant buffer that a uniform register names.
- The ray tracing instructions.
- Jumps and calls to an absolute address.
- What the unexplained fields do.
- Lichii and NAK do not agree on two memory orders. NAK has 0 as weak and 4 as constant, Lichii has them the other way
  round. The table follows NAK.
