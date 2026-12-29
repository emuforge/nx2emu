# The kernel

The console's kernel gives a program its memory, its threads and its handles, and carries messages to the
services. nx2emu does this itself, in `nx2-kernel`: no code of the console's kernel runs. The
system-call semantics follow Switch/Switch 2 HLE kernel behavior (see
[Attribution](../../ATTRIBUTION.md)).

## A program's memory

An application has 39 bits of addresses.

| Region | Size | What it is for |
|---|---|---|
| code | as large as the modules | `rtld`, `main`, `subsdk0` to `subsdk9` and `sdk`, one after another from 2 GiB on |
| alias | 64 GiB | messages, and in its upper half what the program places itself |
| heap | 16 GiB | `SetHeapSize` |
| stack | 2 GiB | the first thread's stack, and other stacks through `MapMemory` |
| kernel | 64 GiB | the threads' own storage, 0x200 bytes each |

The sizes are from `k_address_space_info.cpp`. The console puts the regions at random places. nx2emu always uses
the same ones, so that a run can be repeated, and leaves a GiB free between two regions.

Each stretch of memory has a state, a permission and attributes, which `QueryMemory` shows. The state says what
else may be done with it (`k_memory_block.h`).

## How much memory there is

| What | Value | From |
|---|---|---|
| backing physical pool (`MEMORY_SIZE`) | 20 GiB (12 GiB console RAM + 8 GiB graphics server headroom; host pages allocated on first write) | `nx2-kernel` |
| memory for applications | 9809 MiB | 12 GiB console memory layout |
| what a program may use of it | all but what its metadata sets aside | not limited to the size of the heap region |
| the region for the program's own placing (`GetInfo` 29 and 30) | the upper half of the alias region | guess |
| remote memory, and how much of it is used (31 and 32) | 0 | console value unknown |
| the step of mappings (33) | 4 KiB | guess |
| page tables in use (17) | 0 | guess |

On 16 KiB-page hosts (macOS Apple Silicon), `crates/nx2-kernel/src/pages.rs` (`Pool::take_aligned`)
aligns fresh physical allocations of 16 KiB or more to the target virtual address modulo 16 KiB so
interior guest pages coalesce into contiguous 16 KiB host pages without wasting the small 4 to
12 KiB alignment gaps (which are returned to the free pool).

nx2emu uses the same alias region and remote memory policy for every title without per-game overrides.

## Threads

There are six cores for a program (`CORES = 6`), and one thread of the host (`core 0` through
`core 5`) runs each. On Linux, each core thread applies `nx2_types::affinity::pin_cpu_core` to keep
guest cores off the dedicated GPU pipeline cores and within the primary L3 cache domain on
8+-core CCDs. A system call returns to the kernel's loop, so a thread that waits is an entry in a
table and takes no thread of the host.

- A core runs the first thread of the best priority in its queue. A thread that becomes ready with a better
  priority takes the core.
- A core with an empty queue takes the best thread that waits for a busy core and may run on this one.
- Threads of priority 59 take turns of 10 ms on their core, on core 3 those of priority 63
  (`global_scheduler_context.cpp`).
- The console has eight cores. The two that programs do not get stand for the first two when a program names them.

## Waiting

A look at a value and the wait for it happen under one lock, which blocking system calls take. So a signal comes either
before the look or after the wait has begun, and none is lost. Stateless system calls (`GetSystemTick`,
`GetCurrentProcessorNumber`, `GetThreadId`, `GetInfo`, etc.) and uncontended `SignalToAddress`
(`SignalAndIncrementIfEqual` via atomic CAS when no waiters are queued on that address bucket) complete lock-free
without taking the kernel lock.

- **Locks.** A lock is a word with its owner's handle, and bit 30 says that others wait. The kernel is only asked
  then. `ArbitrateUnlock` gives the lock to the most urgent thread that waits, and to that one the others that do.
- **Priority inheritance.** The owner of a lock is as urgent as the most urgent thread that waits for it, and so is
  the owner of a lock that this one waits for (`k_thread.cpp`).
- **Condition variables.** A thread that is signalled takes its lock in the kernel, or goes on to wait for the
  lock's owner. It keeps its time limit there (`k_condition_variable.cpp`).
- **Addresses.** `WaitForAddress` and `SignalToAddress`, with the 64-bit form of the Switch 2
  (`k_address_arbiter.cpp`).
- **Objects.** `WaitSynchronization` waits for events, threads and the process. An event stays signalled until it is
  cleared.
- A wait with a time limit ends two ticks after its deadline, and sleeping cores wake on the earliest queued deadline.

Something outside of the kernel, such as the graphics processor, signals an event without that lock. It leaves the
event's number for core 0 and wakes that core through an atomic `Bell`.

### Threads that must not be interrupted
At 0x108 of its storage a thread finds what it adds to the system counter to get the time that it ran. The kernel writes it when the
thread gets a core. A new thread starts with the FPCR and FPSR of the thread that made it.

A thread counts at 0x100 of its storage (16 bits) how often it asked not to be interrupted. When its core would go to another thread at an interruption
while the count is not zero, the kernel leaves it the core and writes 1 to the 16 bits at 0x102. The thread calls `SynchronizePreemptionState` when it is
done: the flag becomes 0 and the core is free for others. If the thread waits meanwhile, its core does nothing. The kernel here only does this
when another thread is due; the console does it at any interruption, so programs call it more often on hardware.

## Messages

A thread writes a message into its own storage, or into a buffer, and `SendSyncRequest` gives it to the service of
the session. The service answers at once. When it cannot, it names an event: the thread waits for that event, and
then makes the same system call again. For long work, such as a large read, it gives a function: one of three threads of the
host runs it without the kernel's lock, and its result is the answer.

- Both forms are read: the older one with a header in its data, and the shorter one whose command is in the type.
  An answer in the shorter form has one word for the result (row N22).
- A session can become a domain, which has several objects under one handle. A copy of a session has the same
  objects.
- The objects of a session are closed with the last copy of it.
- After a message that closes a session, `SendSyncRequest` returns "session closed" (123).
- Shared memory and all that services take is in the part of main memory that applications do not get.
- A service can hold pages of main memory until its work is done, as the graphics processor needs it. When the program
  gives such a page back, its queries count it as free. Nothing gets it, and nothing clears it, before the last hold
  ends. If only held pages are left, a call that needs memory gives "out of memory" (104).
- Transfer memory is locked, with the permission that the program asked for, until its handle is closed and no service
  keeps it.

## What is there

- **Memory:** `SetHeapSize`, `SetMemoryPermission`, `SetMemoryAttribute`, `SetGpuMemoryAttribute`, `MapMemory`,
  `UnmapMemory`, `MapPhysicalMemory`, `UnmapPhysicalMemory`, `QueryMemory`, `MapSharedMemory`, `UnmapSharedMemory`,
  `CreateTransferMemory`.
- **Threads:** `SynchronizePreemptionState`, `CreateThread`, `StartThread`, `ExitThread`, `SleepThread`, priorities, core masks, `GetThreadId`,
  `GetCurrentProcessorNumber`, `GetSystemTick`.
- **Waiting:** `ArbitrateLock`, `ArbitrateUnlock`, `WaitProcessWideKeyAtomic`, `SignalProcessWideKey`,
  `WaitForAddress`, `SignalToAddress`, `WaitSynchronization`, `CancelSynchronization`, `CreateEvent`, `SignalEvent`,
  `ClearEvent`, `ResetSignal`.
- **Messages:** `ConnectToNamedPort`, `SendSyncRequest`, `SendSyncRequestWithUserBuffer`.
- **The rest:** `GetInfo`, `CloseHandle`, `GetProcessId`, `OutputDebugString`, `Break`, `ExitProcess`.

Code that a program makes, `MapTransferMemory` and sessions that a program makes itself are not there yet. A call that
is missing is logged once with its number and name. With `strict` the run ends there, and without it the program gets
the error "not implemented" (33).

## Differences from the console

- `SleepThread` with -2 does the same as with -1.
- The system calls that a program's metadata allows are read, and not enforced.
- 32-bit programs are refused.
- An answer does not say how much was written to each pointer buffer.
- Pointer buffers inside the message itself are not read.
- A request for an object that a domain does not have gets the error 261 of module 10, which is a guess.
