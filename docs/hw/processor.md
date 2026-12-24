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

**Not modelled:** the alignment check of the stack pointer, and WFE and YIELD as anything but NOP. What an exclusive store does not
notice is [below](#exclusive-accesses). An address with anything in its top byte, such as a tag, is a fault here for a load, a store or an instruction
fetch. A processor that is set up to ignore that byte does the access. How the console sets it up is not known.
`AddressSpace::tagged` says when a fault is only for that reason.

## Memory

- **Main memory is one mapping of the host**, and an address space is a table with an entry for each page of 4 KiB. The
  interpreter and the system's services look a page up and then use main memory's own mapping, which never goes away. So
  an access is not disturbed when another thread unmaps the page at that moment: it is done as if it had come before.
  **A known difference:** such a write can reach main memory just after unmapping has ended. The console waits for it.
- Mappings are kept as ranges. The host only gives memory for pages that are written.
- **Exchanges** of 1 to 16 bytes are one operation of the host, also against plain stores and exchanges of other sizes.
  A plain load or store of 16 bytes is two of 8.
- **For a recompiler**, `AddressSpace::host_view` reserves the whole 39-bit space in the host and maps the same memory
  there, with the guest's permissions. A page that the renderer watches cannot be written there, and one that only the
  graphics card has cannot be read, so generated code faults and does the access the slow way. Nothing uses it yet.
- This needs Linux on x86-64. Everywhere else a slow version with safe code runs, and the tests compare the two.

### Exclusive accesses
STXR has to fail after another thread has written there, also when the value is the same as before. A list without locks
relies on it: others can take its head and put it back meanwhile, with another element behind it.

- Each 64 bytes of main memory have a version (`crates/nx2-mem/src/monitor.rs`). LDXR notes it. Each exchange that writes
  (STXR, CAS, SWP, LDADD and its relatives, and those of the kernel) changes it, and STXR fails when it has changed. The
  check and the write of STXR are one step for all other exchanges.
- 65,536 versions are shared by all of memory, so an STXR can fail without a reason, which Arm allows too.
- **A known difference: a plain store of the same value is not noticed.** On an Apple M2, STXR failed after it in each of
  2,000,000 rounds. A store of another value is noticed. To catch it, each store would have to look at the version: in the
  interpreter that is 0.3% more instructions in a game's start, and in generated code 17% more code and roughly 7% more
  time in its most frequent blocks. Dynarmic has the same difference.

## Where the facts are from

Bit patterns, the system registers and their values, and the choices for tags and PACGA are from dynarmic as it is in
Lichii. What each instruction does follows the pseudocode of Arm's manual.

## How it is checked

- All 2^32 words are tried in a test: none matches two operations.
- `cargo run --release -p nx2-cpu --example decoder-against-llvm -- llvm-mc` compares which words are known with
  LLVM's disassembler.
- Tests have instructions with results worked out by hand, published values for CRC, AES and SHA, and comparisons with
  the host's arithmetic.
- `cargo run --release -p nx2-cpu --example speed` measures the interpreter with a small loop.
- **Order between threads:** 32 small programs (`crates/nx2-jit/tests/litmus`) run on two to four threads. Which results
  are allowed is read from Arm's own model, `aarch64.cat` in herdtools7. In 31 of them the interpreter shows none that
  is not allowed (20,000 rounds each). A load never overtakes a store in it, which is stricter than Arm.
  The 32nd is the known difference of exclusive stores, above.
- **26 of the same programs on an Apple M2**, up to 2,000,000 rounds each, showed no result that the table forbids. Of
  the surprising results that are allowed, it showed those of store buffering (2% to 10% of the rounds), and never those
  of plain message passing, load buffering or IRIW. So the test has shown that it can see store buffering, and not that
  it can see a wrong message passing, load buffering or IRIW.
- **A list without locks** under four threads, 100,000 rounds each, never has one element in two threads. A version that
  compared only the value broke it in 10 of 10 runs.
- **Blocks for a recompiler:** the `probe` example of `nx2-jit` has two first translators, one with Cranelift and one with
  an x86-64 emitter of our own, in the same small recompiler. `probe compare 2000` runs made blocks in the interpreter
  and in both, compares registers, flags, memory and exits, and names the operation at which a block goes wrong.
  `probe work` and `probe boot` run a program of our own and a game's start, to be measured with `perf stat`. The `blocks` example counts
  what a game's start runs and records its most frequent blocks as further input. Such a file has the game's code, and
  never goes into the repository. Blocks that end with a memory fault are not compared yet, nor are vector registers.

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

**On an Apple M2** (212,495 cases of 251 operations, seeds 1 and 2) all floating point, with half precision and the flags
in FPSR, all other vector instructions, integers, loads and stores give the same as the interpreter. 779 cases differ:

| Where | Cases | The M2 | The interpreter |
|---|---|---|---|
| PACGA | 483 | a value from its secret key | a guess |
| XPACI, XPACD, XPACLRI | 187 | make the top bits those of a valid address | leave the pointer as it is, which is the same for every valid address |
| MSR FPCR | 97 | keeps bits 8 to 12 and 15, which turn on traps, and 16 to 18, 20 and 21 | they stay 0 |
| IC IVAU with XZR | 12 | faults, as nothing is mapped at address 0 | does nothing |

**Not proven on any Arm processor:** memory tagging, which the M2 does not have, signed pointers, branches, system calls, and exclusive stores that
succeed, as each case is one instruction and no load comes before it.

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
