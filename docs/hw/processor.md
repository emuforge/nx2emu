# The processor

Games run on Arm cores in 64-bit mode (A64), as user programs (EL0). The code is `crates/nx2-cpu`, and the memory
that it works on is `crates/nx2-mem`.

## How it is emulated

An interpreter does one instruction after another. It is the reference that a recompiler will be compared with, and is
too slow to play with.

- **One table** (`decoder.rs`) has 265 operations with their bit patterns. An instruction that is not in it, or is not
  written, stops the program with `Undefined`. It is never skipped.
- **Floating point** (`float.rs`) is done in integers, and so does not depend on the host: rounding modes, NaN rules,
  flushing of small numbers, and the flags in FPSR.
- **A system call, a breakpoint or a fault** ends the run and is given to the kernel.

| Group | State |
|---|---|
| Integers, branches, flags, CRC-32 | done |
| Loads, stores, exclusives, atomics (LSE), ordered accesses | done; every ordered access is a full fence |
| Vectors, dot product, SQRDMLAH | done |
| Floating point in half, single and double precision | done |
| AES, PMULL, SHA-1, SHA-256 | done |
| Pointer authentication | the pointer stays as it is, and a check always passes. PACGA's value is a guess |
| Memory tagging | all tags are 0 |
| FCADD, FCMLA, SHA-3, SHA-512, SM3, SM4 | missing |

**Not modelled:** the alignment check of the stack pointer, ignored top bytes of addresses, and WFE and YIELD as
anything but NOP. An exclusive store succeeds when the value in memory is still the one that was loaded, also when
another core has written the same value in between. A 16-byte exchange is not atomic against plain stores of another
core.

## Where the facts are from

Bit patterns, the system registers and their values, and the choices for tags and PACGA are from dynarmic as it is in
Lichii. What each instruction does follows the pseudocode of Arm's manual.

## How it is checked

- All 2^32 words are tried in a test: none matches two operations.
- `cargo run --release -p nx2-cpu --example decoder-against-llvm -- llvm-mc` compares which words are known with
  LLVM's disassembler.
- Tests have instructions with results worked out by hand, published values for CRC, AES and SHA, and comparisons with
  the host's arithmetic.

### One instruction at a time, against something else

The `vectors` example of `nx2-jit` makes cases for each bit pattern except SVC and BRK, with random and chosen
registers, flags, rounding modes and memory. A seed always gives the same cases. On an Arm computer with macOS or Linux,
the first line runs them on its own processor, and the second shows on any computer where the interpreter differs:

```sh
cargo run --release -p nx2-jit --example vectors -- run RESULTS
cargo run --release -p nx2-jit --example vectors -- compare RESULTS 3
```

RESULTS says what the processor has, what was not run and why, and which instructions it refused. Branches, WFE and WFI
are never run this way. `crates/nx2-jit/examples/vectors/pack.sh vectors.tar` packs only the crates that this needs, for
a computer without network.

For another emulator, `make`, `inputs`, `pack` and `compare` do the same with files: see the top of
`crates/nx2-jit/examples/vectors/main.rs`.

**On an Apple M2** (82,944 cases of 258 operations, seeds 1 to 3) all floating point, with half precision and the flags in
FPSR, all other vector instructions, integers, loads and stores give the same as the interpreter. 404 cases do not
count, as they had their address in a register that the program needs itself. What differs:

| Where | The M2 | The interpreter |
|---|---|---|
| Memory tagging | does not have it | tags are 0 |
| PACGA | a value from its secret key | a guess |
| XPACI, XPACD, XPACLRI | make the top bits those of a valid address | leave the pointer as it is, which is the same for every valid address |
| IC IVAU | faults for an address that is not mapped | does nothing |
| MSR FPCR | keeps bits 8 to 12 and 15, which turn on traps, and 16 to 18, 20 and 21 | they stay 0 |

**Compared with dynarmic** as it is in Lichii: 444,000 cases, seeds 1 to 4. dynarmic does not have half precision in most
operations, SQRDMLAH, SQRDMLSH, SETF8, SETF16, SUBP, SB and DC CVADP, so 15% of the cases say nothing. In the others, all
registers, flags and memory are the same, except for these. In each, Arm's published pseudocode (December 2022) says what
the interpreter does, and for DC ZVA and FPSR the M2 does the same:

| Where | dynarmic | The pseudocode |
|---|---|---|
| DC ZVA | clears 64 bytes from the address | clears the block that the address is in |
| ADDG, SUBG, IRG, LDG | leave the tag bits of the address | with tags turned off, they become 0 |
| GMI | takes tag 0 | takes the tag from the address |
| MSR FPCR | keeps the bits that turn on traps | they stay 0 on a processor without such traps |
| FPSR, IDC | never set | set when a small input is flushed to 0 |
| FPSR, vectors | can have flags from lanes that are not used | only from the lanes of the operation |
| FPSR, conversion to an integer out of range | IXC, or nothing | IOC only |
| FPSR, results flushed to 0 | UFC and IXC | UFC only |
| FPSR, NaN as the addend of a fused operation | can have flags of the product | none, as nothing is rounded |
| FPSR, estimates, maximum and minimum | IXC, or IOC for a quiet NaN | IOC for signaling NaNs and roots of negative numbers, DZC for 0 |

The differences in FPSR are 13,145 cases. They were sorted by kind, and one or two of a kind were worked through by hand.
