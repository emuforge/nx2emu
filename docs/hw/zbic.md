# ZBIC

A second way to pack the segments of an NSO, which newer games use. Bit 7 of the flags in the
NSO header says so ([game files](game-files.md)). The reader in nx2emu was written from this page
and RFC 8878 only.

**ZBIC is Zstandard with one table stored in another way.** Everything about Zstandard here is in
[RFC 8878](https://www.rfc-editor.org/rfc/rfc8878), and is not repeated. The packed data of a
segment is one frame.

## What differs from a Zstandard frame

| Part | Zstandard | ZBIC |
|---|---|---|
| Magic number | `28 B5 2F FD` | `5A 42 49 43` ("ZBIC") |
| Description of an FSE table | RFC 8878, 4.1.1 | the one below |

Nothing else: frame header, blocks, literals, Huffman streams, sequences, the default tables, repeated
tables, the checksum and all limits are the same. An FSE table is described in four places:

- the three tables of a sequences section (literals lengths, offsets, match lengths), where their mode says that a
  table follows,
- the table that unpacks the weights of a Huffman tree. The length of the tree's description, in its first byte, counts the table too.

## Description of a table

A table has a **total** of 2^L and symbols from 0 to a highest one. Each symbol has a probability: a number of the
total's parts, 0, or -1 for "less than 1". A -1 takes one part of the total. This is as in RFC 8878.

| Byte | What |
|---|---|
| 0, bits 0 to 6 | N, the number of bytes that follow |
| 0, bit 7 | F: 1 if a probability can be -1 |
| 1 to N | one large number, the least significant byte first |

So the description has N + 1 bytes, and what comes after it starts at the next byte.

### The large number
It is a number in mixed radix: values are taken from its low end, one after another. To **take a value below W** from X is:
the value is X mod W, and X becomes X div W.

X does not have to be held as a whole. A register of 64 bits is enough: it starts at 0 and is filled from the last byte
of the description towards byte 1. To **fill** it is: as long as it is below 2^40 and a byte is left, X becomes X * 256 + that byte.
It is filled at the start and after each value that was taken. **The writer counts on this.** It is not the same as one division
of the whole number when N is above 6, as the bytes that are added later take their place below what is left.

### The values, in their order
1. A value below 52. The **highest symbol** S is this value + 1.
2. A value below 8. **L** is this value + 5.
3. A value R below 2^L. The **last sum** is R + 1, and with F it is R + S + 2.
4. The sums, as below.

### The sums
Each probability is made positive or zero first, by adding F to it. C(i) is the sum of these numbers for all symbols below i. So C(0) = 0,
C(S + 1) is the last sum, and the numbers never go down. That is what binary interpolative coding is for (A. Moffat and L. Stuiver,
"Binary Interpolative Coding for Effective Index Compression", Information Retrieval 3, 2000): the middle one is
between its neighbours, so it needs only a value below their distance + 1.

- P is the smallest power of two that is above S. C(P) is the last sum too. S is 1 to 52, so P is 2 to 64.
- **A range from a to b**, with C(a) and C(b) known, gives C(m) for its middle m = (a + b) / 2: a value below C(b) - C(a) + 1 is taken, and
  C(m) is C(a) + that value. When C(a) and C(b) are the same, nothing is taken, and all between them are the same too.
- **The order:** first the middle of the range, then everything in its **upper** half (m to b), then everything in its lower half (a to m), and so on
  in each half. A range of length 1 has no middle. It starts with the range from 0 to P.

For P = 8 the middles come in this order: 4, 6, 7, 5, 2, 3, 1.

The probability of symbol i is C(i + 1) - C(i) - F, for i from 0 to S.

### Checks
A description is refused when

- there are not at least N + 2 bytes from its start to the end of what it is in (something always follows a table),
- S is above the highest symbol that this table may have, or L above the largest for it (RFC 8878 has both),
- the probabilities, each -1 counted as 1, do not add up to 2^L,
- a byte is left when all sums are known.

The first check and the last two are what known readers do. They do not check whether X is 0 at the end.

### An example
`85 23 EB 20 BE 14`: N is 5 and F is 1. X is 0x14BE20EB23, all of it at once.

| Taken below | Value | Means |
|---|---|---|
| 52 | 3 | S = 4, so P = 8 |
| 8 | 0 | L = 5, a total of 32 |
| 32 | 29 | last sum 35: C(5) and all after it, up to C(8) |
| 36 | 31 | C(4) = 31, between C(0) = 0 and C(8) = 35 |
| 5 | 4 | C(6) = 35, between 31 and 35 |
| none | | C(7) = 35, between 35 and 35 |
| 5 | 4 | C(5) = 35, between 31 and 35 |
| 32 | 11 | C(2) = 11, between 0 and 31 |
| 21 | 1 | C(3) = 12, between 11 and 31 |
| 12 | 11 | C(1) = 11, between 0 and 11 |

The sums are 0, 11, 11, 12, 31, 35, and the probabilities 10, -1, 0, 18, 3. They add up to 32 with the -1 as 1.

## How nx2emu reads it

`crates/nx2-formats/src/zbic.rs` makes a Zstandard frame of it, and gives that to the reader for Zstandard (`ruzstd`):

1. The frame header is copied with the other magic number. The checksum is of the unpacked data and stays. It is checked if the frame has one.
2. In each compressed block, the tables are found from the headers of its two sections. No stream is unpacked for that.
3. Each table is read as above, and written as RFC 8878, 4.1.1 has it.
4. The sizes that count a table are corrected: that of the block, the compressed size of the literals, and the first byte of the Huffman
   tree. The size of the literals can need the next larger form of its header.

A frame is refused when a new size is over its limit in Zstandard: 127 bytes for a tree, 1,023 for literals in one stream, and
128 KiB for a block. That has not been seen, and nobody has shown that it cannot happen.

A frame without a checksum can be damaged and still unpack, to wrong data. A module has a SHA-256 of each segment for that, which is checked when its flags
say so.

## Fixtures

`crates/nx2-formats/tests/zbic/` has made-up data, and nothing of a game:

- `NAME.zbic` and `NAME.zst`: the same data, packed both ways. `raw` has only stored data, `mixed` has several blocks, and
  `checksum` has the frame's checksum.
- `tables.txt`: 120 descriptions of tables, each with L and the probabilities.

## Where this is from

The facts are from reading and running an existing program for the format, `zstd.c` in
[kinnay/zbic](https://github.com/kinnay/zbic), which has it from [Atmosphère](https://github.com/Atmosphere-NX/Atmosphere). The credit for
finding out how the format works is theirs. None of its code is here or in nx2emu,
as its license is not clear enough for that. The rule for the order gives the same order as that program for every P. 20,000 random tables, packed as this page says, were
read by it with the right result.
