# Savestates

**Current status: savestates are not yet implemented in nx2emu.** Calling `Console::save` or
`Console::load_state` returns an explicit error (`"nx2emu does not have save states yet"`), and
standalone `nx2emu` does not bind savestate hotkeys or expose savestate slots.

Persistent console saves (such as player save data, device saves, and cache storage) are fully
implemented and stored atomically in `saves/<program>/` ([Saves](hw/saves.md)).

## Why live-core savestates are deferred

nx2emu is a live multi-threaded core (`Pace::Own`) running six concurrent A64 cores, an HLE kernel
and service layer with open IPC sessions and async workers, a 20 GiB virtual-backed guest memory
pool, and a four-stage asynchronous Vulkan 1.3 GPU pipeline (`graphics` -> `draws` -> `GPURender`
-> `VulkanWorker`). Producing a deterministic, portable savestate requires:

1. **Coordinated quiescence:** pausing all six guest cores at clean instruction boundaries,
   draining in-flight IPC worker jobs, and flushing `graphics`, `draws`, `GPURender`, and
   `VulkanWorker` so no command lists or GPU memory holds remain in flight.
2. **GPU-to-guest memory coherence:** downloading all GPU-modified buffers and render targets back
   into guest physical memory before serializing RAM, so a state saved on one Vulkan driver or
   card can load cleanly on another.
3. **Sparse physical RAM encoding:** serializing only committed guest physical pages (rather than
   the full 20 GiB reservation) with compression so savestate files remain compact and fast to
   write.
4. **HLE handle and session serialization:** encoding every live kernel object (threads, events,
   transfer/shared memory, sessions) and service object (`fsp-srv`, `nvdrv`, audio/video decoders,
   `hid`, `vi`) in stable, versioned binary records.

## Planned `forge-state` design

When savestates are implemented, nx2emu will follow the emuforge `forge-state` standard:

- **Envelope and integrity:** `forge_state::pack` / `forge_state::unpack` header carrying the
  emulator name, canonical title identifier (`program_id`), and integrity checksum so damaged
  states or states from another title are rejected before mutating live state.
- **Ordered versioned sections:** one 4-byte tagged, versioned little-endian section per major
  subsystem (`CORE`, `MEM `, `KERN`, `SERV`, `AUD `, `VID `, `GPU `, etc.), with every section's
  serialized layout pinned by a `the_saved_layout_of_..._is_pinned` test in its owning crate.
- **Atomic validation and load:** the full stream is validated (`forge_state::check`) and decoded
  before replacing live machine state; invalid or out-of-range fields never cause a panic or leave
  the machine half-loaded.
- **Player saves stay separate:** console save files in `saves/<program>/` remain outside
  savestates (consistent with Commandment 6 for consoles with filesystem storage), so loading an
  older savestate never overwrites or destroys a player's saved progress.
