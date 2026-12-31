# Performance

How nx2emu achieves high throughput across CPU, GPU, memory, and media decoding without altering
guest-visible behavior, how equivalence is verified, and how to reproduce headless benchmarks.

Per-game frame rates and compatibility outcomes belong in the
[compatibility database](https://emuforge.org/emulators/nx2emu/compatibility/), never here.

## Optimization architecture

| Area | Optimization | Why output stays equivalent |
|---|---|---|
| GPU pipeline | **Four-stage split GPU pipeline** (`graphics` -> `draws` -> `GPURender` -> `VulkanWorker`) plus `GPUSnapshot` and `GPUFencingThread`, connected by a lock-free 1024-slot SPSC ring (`nx2_render_follower`) with cache-line-padded atomics, batched `Release`/`SeqCst` retirement during bursts, steady-state split-ring batching with reduced fence polling and `FastHash`, low-burn front polling with deduplicated `Condvar` parking (zero busy-wait on `GPURender` and producer-aware parking on `draws`), inline fast paths in `front_threed_inner` for non-executable unknown 3D methods (including an inline unknown-method cache) and hot draw/index/query methods, fast-pathed `DRAW_BEGIN`/`DRAW_END`/`VERTEX_BUFFER_FIRST`/`VERTEX_BUFFER_COUNT` dispatch in `maxwell_3d_call_method_back`, unwatched non-rendered register groups in `WATCH_MASK`/`HLE_WORDS`, skipped dead `regs_cb` writes when `!track_shadow`, inline front `back_owned` clear, zero-alloc syncpoint/WFI entries, front instance-loop write skipping and macro `pending_instances` coalescing (`FrontSkipsLoopWrite`), and direct-release semaphore mirror suppression (`is_direct_release_word`) | Front-to-back hazard tracking (`Writes`) and `Semaphores` serialize list dependencies; `FrontSkipsLoopWrite` skips only unchanged loop writes with zero dirty flags and flushes coalesced instances before any non-loop write or macro exit; back-owned and `Replay`-mode methods stay on `front_threed_slow`; synchronous `Lent` calls, flushes, fences, and batch boundaries publish with `SeqCst` and wake the consumer so no wakeup or readback ordering is ever lost, and mirrored reports are suppressed only after a direct release to the same GPU word |
| GPU address translation | **32-byte half-cacheline `Space` TLB** (4096-entry direct-mapped cache with zero cache-line splits), 8-entry MRU `Space` lookup cache cleared cleanly on unmap/remap, split `remap_serial`/`remap_host_serial` tracking (invalidating positive caches only on overwrite, sparse remap, or unmap rather than fresh allocations), compact 24-byte `GpuRangeMemo` with MRU promotion in `BufferCache`'s 8-entry `gpu_range_tlb`, direct `Memory::word` and contiguous physical-RAM fast path in `Memory::read`, O(1) contiguous `DeviceRanges::find` direct pointers (`get_direct_ptr`), pre-resolved flat host-pointer `Snapshot` matching in `DescriptorTable`, read-first `FastPageBitmap` writes with an 8-entry recent-range cache and whole-word fills, and O(1) range-overlap precheck for syncpoint-page reads | Unmapped, sparse, multi-run, and `DeviceRanges` reads fall back to `read_slow` with identical zero-fill and `keep_writes` behavior; overlapping reads slice the exact syncpoint page intersection; positive range caches and descriptor snapshots invalidate on `remap_serial`/`remap_host_serial` and translation generation changes while full page-table TLBs invalidate on `map_serial` |
| GPU draw/dispatch | **Unlent draws, clears (including already-zero render-target clears verified via AVX2 `PhysicalMemory::is_zero`), DMA buffer copies/clears, GPU-modified `SurfaceCopy` blits, conditional rendering, and compute dispatches** with 32-byte `[u64; 4]` `DirtyState::Flags` bitsets, prepacked custom `vulkan_key_mask` pipeline keeps and flattened `nx2_render_view` packing, active-device `dynamic_state_mask` with a VertexInput-only fast path skipping non-vertex updaters, zero-texture fast path in `configure_render_impl`/`configure_render_targets`, precomputed `any_uses_render_area` check, 128x2 `RenderImageCache` (with cached RT-feedback classification on hits) paired with a 4-slot relative `DeferredHandleCache` (precomputed handle hashes, zero-copy double-hit, relative GPU-memory cbuf validation, and `inline_min_addr` fast-reject), 16-byte `DeferredStreamUniform` and L2-hot 256 KiB rewinding `RenderInlineRing` deferred uniform and handle streaming (up to 16 KiB across 5 page chunks), 512-slot `zcopy_page_memo`, empty-delta `begin_graphics_uniforms` skip with `MemoryTracker::is_region_tracked_clean` keep preservation across `sync_serial` bumps, runtime AVX2 hashing for native 64 KiB constant banks, stripped deferred UBO keeps and direct RAM pointers, `UniformStreamReuse` with inline stage slots, cached `DescriptorUpdateEntry`, and hoisted translation generation, epoch-gated `DirectHandleMemo`, cross-pipeline `BackHalfCaches` SSBO restore, `CleanUploadMemo` monotonic shader-read flag, pooled `CommandArena` reuse, stack-allocated `HostBindings`, zero-`Arc` `Scheduler::record_with_worker`, immediate `GPUBack` payload writes, pre-resolved single-page query buffers with zero-alloc query presync, lock-free `QuerySegments`, lock-free 32-page atomic `FastPendingPage` query report tracking, fast multiplicative `QmdStateMap` hashing in `NativeQmdScheduler`, pre-lend hinted-GOB guards on DMA helpers, 8-slot MRU `BoundConstantBuffers` (preserving slot 0 and memoizing `is_range_cached` via `uncached_serial`), AVX2-vectorized `copy_in` and fused `copy_in_if_changed`, 128-draw native submission budget with 100 us fence flush window and folded present staging, and asynchronous command-list page copies (`SharedListPages`) | `draws` snapshots draw parameters and modified inline uniform/handle bytes before posting; `GPURender` applies them in strict FIFO order on its exclusive `RenderUniformResolver` and staging pool; `DeferredHandleCache` validates exact inline/cbuf read offsets and values; `vulkan_key_mask` covers every register read by stage refresh and `FixedPipelineState::refresh`; vertex-input-only fast path runs only when all non-vertex dynamic state bits and RT/viewport/blend checks are clean; cross-pipeline SSBO restore requires matching cbuf/root-table/deletion serials; tracked-clean uniform keeps verify `is_region_tracked_clean` and `is_range_cached` before surviving `sync_serial` changes; watched query buffer handles drain before deletion |
| Texture and render-target cache | **Write-accurate render-target and depth/stencil modification tracking** (skipping redundant modification marks for read-only depth/stencil, zero color write masks, and untouched targets during partial clears), zero-lend `rt_history` color and depth target history tracking for cold async pipeline decisions, clamped depth-feedback tracking, dirty-RT fast-skip, active `gpu_modified_page_filter` and per-page `async_overlap_page_filter` (`ActivePageRefCounts`) tracking, zero-alloc single-copy `ImageCopies` in `copy_image`, and a Switch 2 discrete-GPU VRAM budget (`10 GiB` base + scaler) | Read-only targets still refresh CPU writes and synchronize existing aliases once; only redundant per-draw `modification_tick` bumps that would otherwise trigger unnecessary `vkCmdCopyImage` alias copies and render-pass breaks are elided; `rt_history` clears on CPU writes, unmaps, refreshes, and deletes |
| Buffer cache and read-back traps | **Unlent `read_back` and `finish_read`** avoiding `GPURender` drains on clean, in-flight, and completed buffer readbacks (gated on active `gpu_modified_page_filter` and per-page `async_overlap_page_filter`), unlent GPU-modified CPU write collection (`note_cpu_writes_unlent`), unaliased read-trap disarming (`clear_gpu_written`) after buffer downloads land, `FastPageBitmap::mark_added` gating for `note_deferred_direct`, fast small `copy_out`/`copy_in`, 16-page already-cached `mprotect` gap bridging with narrow per-run permission tightening and RO-view skip paths in `nx2-mem`, `PageMap`/`PageSet` integer hashing in hot caches, single-manager fast path in `for_each_dirty_upload_range`, incremental tiered physical indexing in `nx2-mem` (`Places`), per-page `COMING` `Condvar` coordination in `nx2-mem::fast::Tracker`, and `O(log N)` physical-span/handle indexing in `nx2-services` (`Spaces::find`) | Pages with any live GPU-modified image, pending async overlap download, owed command-list word, or unsubmitted buffer download fall back to draining `GPURender`; pages with live GPU state keep their read traps intact; bridged `mprotect` runs cover only contiguous already-cached pages, and per-page `COMING` serializes only threads touching the same physical page while unrelated cores proceed without convoy blocking |
| Shaders and pipelines | **1:1 safe-Rust shader recompiler (`nx2-shader-recompiler`)** with inline 2-edge CFG lists (`SmallBlockList`), flat SSA incomplete-phi maps, early-out `warp_shared_order_pass`, zero-clone in-place IR texture-array limiting and SPIR-V emission (`emit_spirv_mut` on uniquely owned stages), SPIR-V `DontInline` control for shared multi-call helper functions (skipping Task/Mesh on NVIDIA proprietary drivers), 2048-entry `remap_host_serial`-keyed `stage_addr_cache`, four-part `VK_EXT_graphics_pipeline_library` caching (VertexInput, PreRasterization, Fragment, FragmentOutput) covering both vertex and native Task/Mesh pipelines, 500 us capped single-pipeline cold waits with async native mesh and depth-only target-history skipping, parallel background shader/pipeline compilation pool, persistent on-disk shader and pipeline caches (`ShaderCacheWriter`, `VK_KHR_pipeline_binary`), and isolated Linux NVIDIA shader disk cache (`__GL_SHADER_DISK_CACHE_PATH`, 10 GiB limit) | Cache entries are keyed by shader bytecode hashes, normalized pipeline state, and device/driver capabilities; stale or mismatched entries are discarded and recompiled cleanly, and `Arc::make_mut` preserves copy-on-write safety whenever IR is shared |
| Vulkan descriptors and presentation | **Native `VK_EXT_descriptor_buffer`** (`DescriptorBufferRing`, falling back to push descriptors or update-after-bind pools where unsupported) and Unix zero-copy external-memory frame sharing (`Screen::share` via `VK_KHR_external_memory_fd` and `VK_KHR_external_semaphore_fd`) | Descriptor buffers carry the exact same binding addresses and descriptors with lower driver CPU overhead; `Screen::share` displays the exact presented Vulkan image without a GPU-to-CPU copy |
| Thread scheduling | **L3 cache-domain and physical-core thread pinning** (`nx2-types::affinity`) on Linux: dedicates physical cores (exclusive of SMT siblings) to `graphics`, `draws`, and `GPURender`, keeps `core 0..5` in the same primary L3 domain on 8+-core CCDs, and offloads `VulkanWorker` to the secondary L3 domain on multi-CCD CPUs | Changes only host OS core affinity (`sched_setaffinity`); eliminates cross-CCD L3 cache traffic and involuntary preemption spikes without altering synchronization semantics |
| x86-64 CPU JIT | **Custom low-latency x86-64 emitter (`nx2-jit`)** using BMI1, BMI2, LZCNT, SSE4.2, PCLMULQDQ, AVX2, FMA, and F16C: 128-instruction trace blocks (`JUMPS = 12`), 1 GiB `MAP_NORESERVE` code cache, 64K-entry per-core indirect dispatch table (1 MiB/core for L3 locality), register caching (9 GPR including `RBP` + 12 SIMD, 5-GPR loop pinning, dead-first eviction), dead-flag elimination, hot-path trace recompilation after 4,096 runs, self-healing 2-deep return stack, 6-slot disp8 + loop-invariant software TLB shared across reads/writes with straight-line/cross-branch/leaf-call coalescing and inline contiguous cross-4K-page fast path, RELRO read-only GOT/PLT constant folding (`fetch_ro_u64`) and direct `BR`/`BLR`/`RET` inlining, `BTreeMap`/`BTreeSet` O(log N + K) range invalidation, direct AVX/FMA3/SSE `fast_fp` and SIMD codegen (128-bit and 64-bit FP/FMA vectors, scalar FP/conversions/comparisons, integer/saturating/DSP/dot-product/polynomial/variable-shift/narrowing ops, `LD3`/`ST3` via `VPSHUFB`, `LDP`/`CSET`/`FMOV`/`FABS`, native `TEST` for `TST`, and FP16 arithmetic/FMA via round-to-odd `f64`), inline calibrated invariant `RDTSC` for counter `MRS` (`CNTPCT_EL0`/`CNTVCT_EL0`), 64-retry atomic version spins, `LOCK ADD [RSP], 0` StoreLoad barriers for `STLR`, 39-bit fastmem (`host_view`), and compiled MME macros (`nx2-jit::macros`) | Exact NaN, underflow, and denormal edge cases fall back to `nx2-cpu::Interpreter`; RELRO GOT/PLT folding reads only single mapped, readable, non-writable pages and invalidates on `unmap`/`protect`; `SIGSEGV` fastmem faults unwind exact pre-instruction registers for `Tracker` readbacks, write-tracking, and guest faults; counter `MRS` stays on the interpreter in `--check-jit` lockstep mode |
| Kernel memory and clock | **`BTreeMap`-indexed page holds (`nx2-kernel::pages::Holds`)** for O(log N + K) range cuts and batched `Pool::look` reclamation, lock-free fast paths for stateless SVCs and uncontended `SignalToAddress` (`kind=1`), zero-alloc SVC return handling, lockless atomic `Bell` wakeups, earliest-deadline scheduler wakeups, and direct `FastClock::ticks_if_running` calibrated invariant `RDTSC` (with `as_nanos() >> 5` fallback) in `nx2-core::HostClock` (`31,250,000 Hz * 32 == 10^9 ns/s`) | Piecewise-constant reference counts coalesce held intervals identically to scanning all holds and assert empty state on release; lock-free `SignalToAddress` checks the waiter bucket with `SeqCst` and falls back to the kernel lock whenever waiters exist; invariant `RDTSC` calibrates against `Instant` and falls back cleanly on hosts without invariant TSC |
| ARM64-on-ARM64 JIT and fastmem | **1:1 ARM64 passthrough JIT (`nx2-jit::arm64`)** on Linux, Android, and macOS Apple Silicon: keeps `V0..V31`, `NZCV`, `FPCR`, `FPSR`, and 21 GPRs (`X0..X15`, `X19..X23`) in hardware, emits FP/FP16/NEON/crypto verbatim, chains blocks directly via 1-instruction `B #imm26` inside a `<= 120 MiB` cache, and uses lock-free 6-instruction indirect dispatch (`shared_lookup`) | Spilled guest registers are remapped with 3 scratch registers preserving `NZCV`; exclusives, LSE atomics, `ISB`, `IC IVAU`, `DC ZVA`, and PAuth/MTE fall back cleanly to `nx2-cpu::Interpreter` |
| macOS 16 KiB memory fast path | **Exact 4 KiB inline Soft-TLB + zero-signal `EXIT_MEM_MISS`** on macOS Apple Silicon (`nx2-jit::arm64` + `nx2-mem::fast`): looks up per-4 KiB `TABLE_FAST_READ_BIT` (bit 63) and `TABLE_FAST_WRITE_BIT` (bit 62) directly in `AddressSpace::fast_table()`, maps straight into contiguous `PhysicalMemory::Shared` (`phys_base`), and pairs with 16 KiB phase-aligned physical allocation in `nx2-kernel::pages::Pool::take_aligned` | Avoids 16 KiB host-page permission conflicts (such as 4 KiB thread stacks adjacent to guard pages or `.rodata`/`.data` boundaries) that would otherwise trigger millions of `SIGBUS` kernel traps, while preserving exact 4 KiB read/write/GPU-tracker semantics |
| Video decoding | **Multi-threaded frame-pipelined AV1 decoding (`nx2-video`)** via `glycin-ng-rav1d` with `asm` enabled (up to 6 threads, 4-frame pipeline delay) plus 16-sample auto-vectorized NV12 UV interleaving | `PendingPts` preserves display-order timestamps across delayed frames without dropping or reordering pictures |

## How equivalence is verified

Every optimization is gated by automated verification suites before acceptance:

1. **CPU and JIT lockstep verification:**
   - `cargo test -p nx2-jit` runs 4,000 random blocks, 2,000 random control-flow programs, 2,000
     loops, self-modifying 6-core code, cache-reset stress, and 32 multi-threaded ARM memory-model
     `litmus` tests against `nx2-cpu::Interpreter` on both `x86_64` and `aarch64`.
   - `nx2emu-dev boot FILE --check-jit` executes every block in both `nx2-jit` and
     `nx2-cpu::Interpreter` and panics on the first register, flag, store, or exit mismatch.
2. **Memory backend parity:**
   - `cargo test -p nx2-mem` runs the `compare` suite verifying `nx2-mem::fast` (including
     `host_view`, `fast_table` 4 KiB permission bits, 16 KiB macOS coalescing, watch traps, and
     read-back traps) bit-for-bit against the pure-safe `nx2-mem::slow` reference backend.
3. **Validated Vulkan trace replays:**
   - `nx2emu-dev replay TRACE --frames DIR` runs with `VK_LAYER_KHRONOS_validation` enabled by
     default and asserts zero validation errors (`VUID`s) and zero panics across synthetic and
     captured `.lxtrace` workloads.
   - Comparing rendered PNG outputs with and without split/unlent paths checks for `max_diff = 0`
     pixel parity on deterministic `.lxtrace` replays.
4. **Static and agnostic checks:**
   - `tools/check.sh` runs formatting, strict clippy (`-D warnings`), workspace tests,
     `tools/agnostic.sh` (ensuring no title-specific optimizations or unsafe escapes), `cargo deny`,
     and `forge-docs check .`.

## Reproducing benchmarks

Always build with the standard release profile (`cargo build --release`), record the commit SHA,
host CPU, GPU, driver version, and operating system, and run each measurement sequentially on an
idle machine.

### Headless graphics trace replay benchmark

Warm the shader cache once, then time the second run with validation and PNG readback disabled:

```text
cargo build --release -p nx2emu-dev

# Cold warm-up pass (populates cache folder)
target/release/nx2emu-dev replay path/to/recording.lxtrace \
  --frames /tmp/bench-frames --times --no-validation --cache /tmp/bench-cache

# Warm timed pass
target/release/nx2emu-dev replay path/to/recording.lxtrace \
  --frames /tmp/bench-frames --times --no-validation --cache /tmp/bench-cache
```

Add `--card-times FROM-TO` to measure GPU-side duration between two frame indices, or `--card NAME`
to pin a specific Vulkan device on multi-GPU systems.

### Headless boot benchmark

To measure end-to-end CPU, kernel, services, audio/video, and GPU frame pacing on your own `.nx`
or `.nup` title with a repeatable input script:

```text
target/release/nx2emu-dev boot path/to/game.nx \
  --jit --frames /tmp/boot-frames --every 600 \
  --cache /tmp/boot-cache --times /tmp/boot-times.txt \
  --inputs path/to/script.inputs --seconds 120
```

`--times` records the monotonic clock start and every presented frame timestamp so median, p95,
p99, and frame-rate statistics can be computed offline without perturbing frame pacing.

### Whole-app frame timing and interactive profiling

In standalone `nx2emu`, setting `NX2EMU_TIMES=/tmp/app-times.txt` logs clock start, frame ready,
and `shown` presentation timestamps across the full `forge-app` presentation loop (including
`Screen::share` zero-copy or CPU readback).

For interactive gameplay profiling that pairs `NX2EMU_TIMES` with `NX2EMU_GPU_PROFILE=1`, live
per-thread CPU sampling (`top -H`), host GPU metrics (`nvidia-smi`), and `perf record`, run:

```text
tools/profile-play.sh path/to/game.nx --out /tmp/nx2-profile
```

Play normally through the scenes of interest and close the window; the script writes a combined
bottleneck summary to `/tmp/nx2-profile/report.txt`.

For repeatable scripted A/B timing and per-subsystem telemetry over the standalone `--control-socket`
interface (supporting `--ab BIN_A BIN_B`, `--no-gpu-profile`, `--perf`, `--jit-perfmap`,
`--ref-screenshot`, and `--verify-accuracy`), run:

```text
python3 tools/bench-control.py --ab /path/to/baseline target/release/nx2emu \
  --rom path/to/game.nx --rounds 2 --no-gpu-profile
```

Zero-cost-when-unset profiling environment variables:

- `NX2EMU_GPU_PROFILE=1`: emits per-second engine, cache, register-pack histogram (`pack_top`), wait, and kernel SVC telemetry.
- `NX2EMU_JIT_PERFMAP=1`: writes `/tmp/perf-<pid>.map` for Linux `perf` symbolization of JIT blocks.
- `NX2EMU_JIT_DUMP_PC=0x...`: disassembles a specific guest PC's compiled x86-64 trace to stderr (also available via `tools/bench-control.py --jit-dump-pc`).

## What these measurements do not show

- **No cross-project comparisons:** benchmarks compare one nx2emu commit or configuration against
  another on the same machine, never against other emulators.
- **No automatic CI speed gate yet:** headless replay and boot benchmarks require local Vulkan
  hardware and (for boot benchmarks) the developer's own game files; an automated cross-commit
  speed standard on self-contained synthetic workloads is planned (Commandment 8).
- **Warm vs cold shader compilation:** `--cache` runs measure steady-state throughput after
  pipelines are cached; cold-start stutter depends strongly on host GPU driver compiler speed and
  CPU thread count.
- **Windows x86-64 performance:** Windows currently executes on `nx2-cpu::Interpreter` and
  `nx2-mem::slow`, so Linux/macOS/Android JIT measurements do not apply to Windows builds yet.
