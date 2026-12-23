# The kernel

The console's kernel gives a program its memory, its threads and its handles, and carries messages to the
services. nx2emu does this itself, in `nx2-kernel`: no code of the console's kernel runs. What the calls do is
ported from Lichii, with the files named below. All of them are in `src/core/hle/kernel`.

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
| memory for applications | 9809 MiB | `k_system_control.cpp`, for a console with 12 GiB |
| what a program may use of it | all but what its metadata sets aside | row N37: it is not limited to the size of the heap region |
| the region for the program's own placing (`GetInfo` 29 and 30) | the upper half of the alias region | row N7, a guess in Lichii |
| remote memory, and how much of it is used (31 and 32) | 0 | row N16; the console's value is not known |
| the step of mappings (33) | 4 KiB | row N8, a guess in Lichii |
| page tables in use (17) | 0 | a guess of nx2emu |

Lichii gives two games other values for the alias region and the remote memory, by their program IDs. nx2emu gives
all games the same.

## Threads

There are six cores for a program, and one thread of the host runs each. A system call returns to the kernel's
loop, so a thread that waits is an entry in a table and takes no thread of the host.

- A core runs the first thread of the best priority in its queue. A thread that becomes ready with a better
  priority takes the core.
- A core with an empty queue takes the best thread that waits for a busy core and may run on this one.
- Threads of priority 59 take turns of 10 ms on their core, on core 3 those of priority 63
  (`global_scheduler_context.cpp`).
- The console has eight cores. The two that programs do not get stand for the first two when a program names them.

## What is there

- **Memory:** `SetHeapSize`, `SetMemoryPermission`, `SetMemoryAttribute`, `SetGpuMemoryAttribute`, `MapMemory`,
  `UnmapMemory`, `MapPhysicalMemory`, `UnmapPhysicalMemory`, `QueryMemory`.
- **Threads:** `CreateThread`, `StartThread`, `ExitThread`, `SleepThread`, priorities, core masks, `GetThreadId`,
  `GetCurrentProcessorNumber`, `GetSystemTick`.
- **The rest:** `GetInfo`, `CloseHandle`, `GetProcessId`, `OutputDebugString`, `Break`, `ExitProcess`.

Events, locks, waits, messages, shared memory and code that a program makes are not there yet. A call that is
missing is logged once with its number and name. With `strict` the run ends there, and without it the program gets
the error "not implemented" (33).

## Differences from the console

- `SleepThread` with -2 does the same as with -1.
- The system calls that a program's metadata allows are read, and not enforced.
- 32-bit programs are refused.
