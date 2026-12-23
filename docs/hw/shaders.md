# Shader instructions

The graphics processor runs programs of 128-bit instructions, of the generation that NVIDIA calls shader model 86.
`nx2_shader::isa` reads them, prints them and makes them from text. Nothing translates them to SPIR-V yet.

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

## Missing

- The ray tracing instructions.
- Jumps and calls to an absolute address.
- What the unexplained fields do.
- Lichii and NAK do not agree on two memory orders. NAK has 0 as weak and 4 as constant, Lichii has them the other way
  round. The table follows NAK.
