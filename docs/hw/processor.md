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
- **For a recompiler**, `nx2-mem::fast` runs on Linux (`x86_64` and `aarch64`), Android (`aarch64`), and macOS Apple Silicon (`aarch64`):
  - On 4 KiB hosts (Linux `x86_64`, Linux `aarch64`, Android `aarch64`), `PhysicalMemory` uses `memfd_create` with `MADV_DONTDUMP`, and `AddressSpace::host_view` reserves the whole 39-bit space (512 GiB) and maps guest pages directly with guest permissions. A page that the renderer watches cannot be written there, and one that only the graphics card has cannot be read, so generated code faults (`SIGSEGV`) and falls back to `AddressSpace` / `Tracker`.
  - On 16 KiB hosts (macOS Apple Silicon `aarch64`), `PhysicalMemory` uses Mach VM (`mach_make_memory_entry_64` + `mach_vm_map`) and `host_view` coalesces 16 KiB host pages whenever all four constituent 4 KiB guest pages are contiguous and 16 KiB-aligned. In addition, `AddressSpace` maintains exact per-4 KiB `TABLE_FAST_READ_BIT` (bit 63) and `TABLE_FAST_WRITE_BIT` (bit 62) flags in its flat page table (`AddressSpace::fast_table()`) alongside the contiguous physical base (`AddressSpace::phys_base()`), letting the macOS ARM64 JIT perform exact 4 KiB inline Soft-TLB translations without 16 KiB permission-conflict `SIGBUS` traps.
- On Windows and other unsupported hosts, the `#![forbid(unsafe_code)]` `slow` backend runs with the same interface, and the `compare` test suite verifies `fast` against `slow` on all `fast` targets.

### Exclusive accesses
STXR has to fail after another thread has written there, also when the value is the same as before. A list without locks
relies on it: others can take its head and put it back meanwhile, with another element behind it.

- Each 16 bytes of main memory have a version (`crates/nx2-mem/src/monitor.rs`). LDXR notes it. Each exchange that writes
  (STXR, CAS, SWP, LDADD and its relatives, and those of the kernel) changes it, and STXR fails when it has changed. The
  check and the write of STXR are one step for all other exchanges.
- There are 256 versions, one for each 16 bytes of a page, and all pages share them. So generated code finds the version
  from the address alone, whichever way the page is mapped. An STXR can fail without a reason, which Arm allows too.
- **A known difference: a plain store of the same value is not noticed.** On an Apple M2, STXR failed after it in each of
  2,000,000 rounds. A store of another value is noticed. To catch it, each store would have to look at the version: in the
  interpreter that is 0.3% more instructions in a game's start, and in generated code 17% more code and roughly 7% more
  time in its most frequent blocks. Dynarmic has the same difference.

## The recompilers

`nx2-jit` implements two native dynamic recompilers behind `nx2_cpu::Cpu`: a Linux `x86_64`
recompiler (plus a compiled MME macro JIT in `nx2-jit::macros`) and an ARM64-on-ARM64 passthrough
recompiler (`crates/nx2-jit/src/arm64/`) for Linux `aarch64`, Android `aarch64`, and macOS Apple
Silicon (`aarch64-apple-darwin`). Both match `nx2-cpu::Interpreter` and are selected automatically
by `nx2_core::fastest_cpu()` (or explicitly via `nx2emu-dev boot FILE --jit`).

### Linux x86-64 recompiler

`nx2-jit` makes x86-64 code out of blocks of up to 128 instructions, with an emitter of its own. It
needs Linux on `x86_64` and a processor with BMI1, BMI2, LZCNT, SSE4.2, PCLMULQDQ, AVX2, FMA, and
F16C.

**Why our own emitter.** Ours and one with Cranelift ran the same blocks in the same small recompiler, on a busy
computer, three rounds each. In a game's start, ours took 108 to 132 ns to translate an instruction, and Cranelift 7,000 to
12,100, which decides loading and stutter. A program of our own then ran about 1.5 times as fast with ours, which kept more
in registers and flags. The code was 19% to 26% smaller, and there is one large dependency less. The numbers are of these
two translators, and not of what Cranelift can do at best. The risk of our own is a mistake with registers. The made blocks
are the safety against it: an operation goes in only together with them.

- **A block follows the program:** over a jump to where it goes, into a function and back out of it, over read-only
  GOT/PLT targets folded from non-writable pages (`AddressSpace::fetch_ro_u64`), and on behind a conditional jump
  forward. It ends at a conditional jump back, or at the twelfth conditional jump. The way out in the middle writes
  back only what has changed until there.
- **Registers** stay in the host's from one instruction to the next: up to nine of X and SP (including `RBP`), and up
  to twelve of V, evicting dead registers first. They are written back where a block ends and before the interpreter's
  function needs them.
- **A loop** whose last jump goes to its start pins up to five hot GPRs and loop-invariant software-TLB slots across
  all of its rounds.
- **A block follows the usual way.** At first it goes on behind each conditional jump, and counts how often it is left at
  each one. After 4,096 runs it is made again and goes where each jump mostly went, without counting. In a game, 65% of
  the runs of blocks ended at a jump in their middle before, and nearly three quarters of those jumps are taken at least
  nine times in ten. What is learned about a jump also serves other blocks, and is forgotten when its code changes.
- **Flags** are worked out only when somebody can see them. That is looked for up to eight instructions behind each way
  out, and an access to memory there counts, as it can fault. Between blocks they are kept as LAHF and SETO give them, and
  only get Arm's order when generated code comes back.
- **What is not translated** is done by the interpreter's function. For arithmetic and vectors, the block calls it and goes
  on. `boot --jit` shows by name how often, at the end.
- **Exclusive and atomic accesses** follow the same versions as the interpreter, with two locked instructions of the host
  each. The interpreter's function does pairs, minimum and maximum, and what has to wait for another core.
- **Floating point** uses the host's instructions, with FPCR's rounding and its small numbers as zero, and the host's flags
  become those of FPSR. The interpreter's function does it when the result is NaN or the smallest normal number: which
  NaN comes out, and whether the last was an underflow, is not the same on both processors. It also does it when the
  result and an operand are infinite, as the host says nothing of a small number times infinity. An infinite result of
  other operands has overflowed or was divided by zero, and the host's is right. A small operand that is to be zero stops the host, and the interpreter does
  that instruction. A stop takes long, so after eight at one instruction its block is made again, and then looks for
  small operands before most kinds of arithmetic.
- **One code cache for all cores of an address space** (1 GiB `MAP_NORESERVE` arena). Blocks jump to the next one
  directly, and the distance of that jump is changed when the block is made or taken away. A jump to a register looks
  into a 64K-entry (1 MiB) table that each core has.
- **A call of the guest is a call of the host,** paired with a self-healing 2-deep return stack. When a return matches
  the predicted address, the host returns directly, and otherwise it looks into the table. This forgets all calls when
  generated code comes back, which it does after 65,536 instructions at the latest.
- **What is seldom needed is apart:** ways out, and calls of the interpreter. In a game, much of the time goes into
  fetching code: it runs so much of it that it is not in the host's first cache, and often not in the second.
- **Memory** is accessed through `AddressSpace::host_view`, accelerated by a 6-slot disp8 software TLB (shared across
  reads and writes of the same base register), straight-line and cross-branch base coalescing, and an inline fast path
  for contiguous cross-4K-page accesses. An address is checked before its first use in a block, as the guest's 64 bits
  could otherwise reach memory of the host. When the host faults, the registers are brought to where they were before
  the instruction, and the interpreter does it: it tells the renderer's tracker, or gives the guest's fault.
- **Changed code:** IC IVAU, an unmapping and a change of permission take blocks away (and invalidate folded read-only
  targets). No core starts such a block after that. One that is in it comes to its end first, or to the end of a loop's
  round, as on a console before its next ISB.

**Where it differs from the interpreter:**

- A run can end up to 127 instructions before its budget, where the next block does not fit. A request to halt is only
  seen between runs of generated code, so up to 65,536 instructions later. The interpreter looks at each instruction.
- When a store of several registers crosses into a page that does not allow it, the first ones can be written already. The
  fault and the registers are the same.
- When FPCR wants small numbers to be zero, four flags of FPSR can differ: a result that became zero is also inexact, a
  small operand next to NaN or an infinite one is not told, and one that is small can bring the flags for an invalid
  operation or a division by zero. All results are the same. `nx2_jit::unsure_flags` says when.
- When the instructions of a run are used up, NZCV can be old if the program overwrites it before it reads it.
- A store is seen by other cores later than a load behind it, as Arm allows. The interpreter never shows that.

### ARM64-on-ARM64 passthrough recompiler (`crates/nx2-jit/src/arm64/`)

On `aarch64` hosts (macOS Apple Silicon, Linux ARM64, and Android `arm64-v8a`), `nx2-jit` rewrites
A64 blocks into native A64 instructions with near-1:1 hardware execution:

- **Register contract:** all 32 NEON/FP registers (`V0..V31`), `NZCV`, `FPCR`, `FPSR`, and 21 hot
  guest GPRs (`X0..X15`, `X19..X23`) stay 1:1 in hardware registers. `X28` holds the memory base
  (`host_view` on Linux/Android, `phys_base` on macOS), `X27` holds `&mut ThreadContext`, `X26`
  holds the per-core 64K-entry lookup table (`&table.entries[0]`, with `fast_table` at `[X26, #-8]`
  on macOS), `X25` holds the slice budget, and `X16`, `X17`, `X24` are scratch temporaries. Apple's
  platform register `X18`, host `X29` (FP), host `X30` (LR), and host `SP` are never clobbered.
- **Verbatim passthrough and GPR remapping:** pure FP, FP16, NEON SIMD, and crypto instructions
  (gated by runtime `HostFeatures` detection via `sysctlbyname` on macOS and `getauxval` on
  Linux/Android) emit verbatim; integer instructions touching spilled guest registers (`X16..X18`,
  `X24..X30`, `SP`) remap operands through the 3 scratch registers while preserving `NZCV`.
- **Memory fast paths:**
  - On Linux and Android (4 KiB host pages), loads, stores, pairs, SIMD structures, literal loads,
    and `LDAR`/`STLR` strip TBI0, bounds-check against 39 bits (guarding out-of-range accesses with
    a `PROT_NONE` guard page), add `X28` (`host_view`), and execute directly. `SIGSEGV`/`SIGBUS`
    redirects to `exit_jit` with `EXIT_FAULT` while leaving all resident registers intact.
  - On macOS Apple Silicon (16 KiB host pages), every memory access runs an `NZCV`-preserving exact
    4 KiB inline Soft-TLB sequence against `AddressSpace::fast_table()` (checking TBI0, 39-bit
    bounds, 4 KiB page crossing for multi-byte accesses, and `TABLE_FAST_READ_BIT`/`TABLE_FAST_WRITE_BIT`),
    then indexes directly into contiguous `PhysicalMemory::Shared` (`phys_base`). Any miss branches
    to a cold `EXIT_MEM_MISS` stub without triggering a kernel `SIGBUS` signal.
- **Code cache and chaining:** executable cache clamped to `<= 120 MiB` so every direct branch
  reaches any block or trampoline in a single `B #imm26`, with macOS `MAP_JIT` +
  `pthread_jit_write_protect_np` + `sys_icache_invalidate` and Linux/Android `dc cvau`/`ic ivau`
  cache maintenance, direct two-way block chaining, and lock-free 6-instruction indirect dispatch
  (`BR`/`BLR`/`RET`).
- **Clean fallbacks:** exclusives and LSE atomics (`LDXR`/`STXR`/`CAS`/`AtomicOp`), `ISB`,
  `IC IVAU`, `DC ZVA`, and PAuth/MTE flush resident registers and fall back to
  `nx2-cpu::Interpreter::step`.

## Where the facts are from

Bit patterns, the system registers and their values, and the choices for tags and PACGA follow
dynarmic (see [Attribution](../../ATTRIBUTION.md)). What each instruction does follows the
pseudocode of Arm's manual.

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
- **The recompiler against the interpreter:** `crates/nx2-jit/tests/blocks` compares registers, flags, memory and exits
  for 4,000 made blocks. Every fourth ends with an access at a random address, which mostly faults, and every fourth has another FPCR.
  2,000 made programs with jumps and calls and 2,000 small loops run in parts of 3 to 1,000 instructions, and are compared
  after each, also where blocks are made again after one, two or seven runs. Other tests are for
  the budget, watched pages, addresses outside of the address space, code that changes under six cores, and full memory. The
  32 programs and the list above run on it too. `cargo run --release -p nx2-jit --example probe -- compare 1000000` does
  the same with more blocks, and names the operation at which one goes wrong. Made code allows no stores to itself: what a
  block does that changes itself without IC IVAU is open, and there the two differ.
- **In a game:** `nx2emu-dev boot FILE --check-jit` runs each block in both, and stops at the first difference in
  registers, flags, stores or exits. Only one of the six cores runs at a time then. It does not see what depends on the
  order between cores, nor links, as each block ends there. Exclusive accesses are left to the interpreter, as a store
  of this kind works only once.
- The `blocks` example counts what a game's start runs and records its most frequent blocks as input for `probe`. Such a
  file has the game's code, and never goes into the repository.

### One instruction at a time, against something else

The `vectors` example of `nx2-jit` makes cases for each bit pattern except SVC and BRK, with random and chosen
registers, flags, rounding modes and memory. A seed always gives the same cases. On an Arm computer with macOS or Linux,
the first line runs them on its own processor, and the second shows on any computer where the interpreter differs:

```sh
cargo run --release -p nx2-jit --example vectors -- run RESULTS
cargo run --release -p nx2-jit --example vectors -- compare RESULTS 3
```

`vectors recompiler RESULTS` compares the recompiler with such a file, and `vectors words RESULTS WORDS 8 1` makes one with
cases for a list of instruction words, which `blocks words` counts in a game.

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

**Compared with dynarmic:** 444,000 cases, seeds 1 to 4. dynarmic does not have half precision in most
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
