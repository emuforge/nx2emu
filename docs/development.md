# Development

## Prerequisites

- **Rust toolchain:** the version pinned in `rust-toolchain.toml` (`1.100.0` with `rustfmt` and
  `clippy`).
- **Build tools:**
  - `cmake` and a C compiler (used by `opusic-sys` to build libopus for `nx2-services`'s
    `hwopus`/`hwacod` services).
  - `nasm` on `x86_64` hosts (used by `glycin-ng-rav1d` with its `asm` feature enabled in
    `nx2-video`).
  - A Vulkan 1.3 driver and loader at runtime (plus `VK_LAYER_KHRONOS_validation` /
    `vulkan-validationlayers` when running `nx2-vk` tests or `--validate` / default `replay`
    validation).
- **Check tools** required by `tools/check.sh`:

```text
cargo install --locked cargo-deny
cargo install --locked --git https://github.com/emuforge/forge forge-docs
```

## Building and running checks

```text
cargo build --release
cargo test --workspace
tools/check.sh          # everything CI runs; run before every push
tools/check.sh clippy   # run one or more parts by name
```

`tools/check.sh` supports seven named parts:

| Part | Command | What it checks |
|---|---|---|
| `format` | `cargo fmt --all --check` | Rust formatting across the workspace |
| `clippy` | `cargo clippy --workspace --all-targets --locked -- -D warnings` | Zero clippy warnings on all crates, apps, tests, and examples |
| `tests` | `cargo test --workspace --locked` | All unit and integration tests across the workspace |
| `bins` | `cargo build --workspace --locked` + CLI smoke checks | Builds all binaries and verifies `nx2emu` (`--version`, `--help`, `--install-libretro`), `nx2emu-dev` (`--help`), and `nx2emu-lab` (`help`, `--help`) |
| `agnostic` | `tools/agnostic.sh` | Refuses per-title branches or IDs in `crates/` and enforces `#![forbid(unsafe_code)]` outside the audited low-level crates |
| `licenses` | `cargo deny check` | License compatibility (`GPL-3.0-or-later`), allowed sources (`crates.io` and `emuforge/forge`), and RustSec advisories |
| `markdown` | `forge-docs check .` | Validates `docs/overview.md`, `docs/SUMMARY.md`, all relative links, and pure-Markdown rules |

## Running the standalone app and dual-export libretro / `forge-c` core

```text
cargo build --release -p nx2emu
target/release/nx2emu path/to/game.nx
```

See [Using nx2emu](using.md) for all standalone CLI options, controls, and menu settings. To build
the dual-export libretro and `forge-c` v0.2 shared library for front ends:

```text
cargo build --release -p nx2emu-libretro
```

This produces `target/release/libnx2emu_libretro.so` (Linux), `libnx2emu_libretro.dylib` (macOS),
or `nx2emu_libretro.dll` (Windows).

## Headless developer tool (`nx2emu-dev`)

`apps/nx2emu-dev` provides four subcommands: `mount`, `verify`, `boot`, and `replay`.

### Inspecting and verifying game files

```text
nx2emu-dev mount FILE    # print program ID, version, RomFS file count, and ExeFS entries
nx2emu-dev verify FILE   # read the entire .nx or .nup file and verify every checksum/SHA-256
```

### Booting a title headlessly (`boot`)

```text
nx2emu-dev boot FILE [options] [renderer settings]
```

Without `--frames` or `--no-drawing`, `boot` stops at the first GPU command list and prints its
first 32 words. With `--no-drawing`, the GPU front end runs command lists and macros against
`NullRenderer` (which counts calls and returns `1` for sample queries without drawing). With
`--frames FOLDER`, `nx2-render` draws on the Vulkan device and writes every Nth picture (default
`60`) as a PNG.

| Option | What it does |
|---|---|
| `--strict` | Stop at the first unanswered service or system call |
| `--trace svc` | Print every system call and service call |
| `--seconds N` | Stop the run after `N` wall-clock seconds |
| `--jit` | Run guest cores on `nx2-jit` instead of the interpreter |
| `--check-jit` | Run each block on both `nx2-jit` and `nx2-cpu::Interpreter` (single-core lockstep) and panic on the first divergence |
| `--no-drawing` | Execute command lists and macros with `NullRenderer` |
| `--frames FOLDER` | Render with Vulkan (`nx2-render`) and save PNG frames into `FOLDER` |
| `--every N` | With `--frames`, write every `N`th picture (default `60`) |
| `--steps N` | With `--frames`, dump each draw/launch from picture `N` onward to `steps.txt` and shaders to `programs/` |
| `--card-times FROM-TO` | Measure GPU timing for work between pictures `FROM` and `TO` |
| `--card NAME` | Select a Vulkan device whose name contains `NAME` |
| `--validate` | Enable `VK_LAYER_KHRONOS_validation` during `boot --frames` |
| `--cache FOLDER` | Keep shader translations and driver pipeline cache across runs |
| `--inputs FILE` | Scripted inputs; each line is `SECONDS PLAYER BUTTONS_HEX [LX LY RX RY]` |
| `--times FILE` | Write clock-start and frame-handover timestamps to `FILE` |
| `--sound FILE` | Write mixed audio output to a WAV file |
| `--threads` | Print the state and wait reason of every guest thread at exit |
| `--handheld` | Start the console out of its dock |
| `--dock-at SECONDS` | Toggle docked/handheld mode after `SECONDS` |
| `--fps-limit N` | Cap presentation rate to `N` FPS |
| `--vsync HZ` | Set display refresh rate in Hz (default `60`) |

### Replaying recorded graphics work (`replay`)

```text
nx2emu-dev replay TRACE [--strict]
nx2emu-dev replay TRACE --frames FOLDER [options] [renderer settings]
```

Without `--frames`, `replay` parses a `.lxtrace` recording through `nx2-gpu` and counts records,
draws, clears, and compute launches. With `--frames FOLDER`, it renders every presented frame on
Vulkan (with `VK_LAYER_KHRONOS_validation` enabled by default unless `--no-validation` is passed).

| Option | What it does |
|---|---|
| `--strict` | Stop on the first unhandled GPU method |
| `--frames FOLDER` | Render presented frames to `FOLDER` as PNGs and print handover times |
| `--card NAME` | Select a Vulkan device whose name contains `NAME` |
| `--steps PICTURE[:FIRST[-LAST]]` | Write per-draw/clear/launch metadata for `PICTURE` (or step range) to `steps.txt` |
| `--step-pictures each\|passes` | Write colour target 0 after each step, or all colour targets at pass end, plus compute image outputs |
| `--step-buffers` | Dump up to 4 MiB of step buffers from the GPU and compare against guest memory |
| `--no-validation` | Disable Vulkan validation layers (use when timing with `--times`) |
| `--times` | Print frame timing without reading back or saving PNGs |
| `--card-times FROM-TO` | Measure GPU work duration between pictures `FROM` and `TO` |
| `--cache FOLDER` | Reuse on-disk shader and pipeline cache |

### Shared renderer settings (`boot --frames` and `replay --frames`)

The first listed value is the default:

| Option | Values |
|---|---|
| `--resolution` | `1`, `1/4`, `1/2`, `3/4`, `5/4`, `3/2`, `2`, `3`, `4`, `5`, `6`, `7`, `8` |
| `--anisotropy` | `auto`, `game`, `2`, `4`, `8`, `16` |
| `--textures` | `bc3`, `bc1`, `exact` (ASTC fallback on GPUs without native ASTC) |
| `--memory` | `conservative`, `aggressive` |
| `--gpu-accuracy` | `high`, `normal` |
| `--wait-for-shaders` | Wait synchronously for every pipeline (always on for `replay`) |

## Targeted test suites and generated docs

- **Service documentation table:** `docs/hw/services.md` is generated directly from the dispatch
  tables in `crates/nx2-services` and verified by a unit test. Whenever a service command table
  changes, regenerate it with:

```text
NX2_WRITE_DOCS=1 cargo test -p nx2-services page
```

- **Memory fast-vs-slow comparison:** `cargo test -p nx2-mem` runs the `compare` suite verifying
  `nx2-mem::fast` against `nx2-mem::slow` on Linux (`x86_64`/`aarch64`), Android (`aarch64`), and
  macOS (`aarch64`).
- **CPU and JIT verification:** `cargo test -p nx2-cpu` checks the 265-op A64 decoder and soft-FP
  semantics; `cargo test -p nx2-jit` runs the `blocks` randomized differential suite and the 32
  multi-threaded `litmus` memory-ordering tests on both `x86_64` and `aarch64`. Additional stress
  harnesses live in `crates/nx2-jit/examples/` (`probe`, `vectors`, `blocks`).
- **Audio mixer reference hashes:** `cargo test -p nx2-audio` verifies all 87 deterministic mixer
  and effect cases against `crates/nx2-audio/tests/reference/expected.txt`.

## Cross-platform build notes

- **Linux (`x86_64` and `aarch64`, glibc and musl):** Install `cmake`, a C compiler, and (on
  `x86_64`) `nasm`. Both glibc and musl container builds are driven by `../forge/release/build-linux.sh`
  ([Releasing](releasing.md)).
- **macOS Apple Silicon (`aarch64-apple-darwin`):** Install Xcode Command Line Tools, `cmake`, and
  Homebrew `molten-vk` (`brew install molten-vk`). No `nasm` is required on `aarch64`.
- **Windows (`x86_64-pc-windows-msvc`):** Install Visual Studio Build Tools (MSVC), `cmake`, and
  `nasm` (ensure `nasm` is on `PATH` so `glycin-ng-rav1d` builds its x86-64 assembly).
- **Android (`aarch64-linux-android`):** Requires `ANDROID_HOME` and the Android NDK (`cmake` and
  NDK Clang build `opusic-sys`; no `nasm` is needed on `arm64-v8a`).

## Interactive gameplay profiling (`tools/profile-play.sh`)

To profile real interactive gameplay without manual attach steps, build the release binary and run:

```text
cargo build --release --bin nx2emu
tools/profile-play.sh path/to/game.nx --out /tmp/nx2-profile
```

Play normally through the target scenes and close the window when finished. The wrapper records
frame handover timestamps (`NX2EMU_TIMES`), built-in zero-cost-when-off GPU counters
(`NX2EMU_GPU_PROFILE=1`), live per-thread CPU utilization (`top -H`), host GPU utilization and
clocks (`nvidia-smi`), and `perf record` samples, then prints and saves a combined bottleneck
report to `/tmp/nx2-profile/report.txt`. Pass `--frame-trace` (or `--gpu-sites`) only when GPU
hardware pass timestamps are needed, as frame tracing disables unlent `GPURender` draws.

### Scripted A/B benchmarking (`tools/bench-control.py`)

For repeatable, unattended A/B comparisons on standalone `nx2emu`, `tools/bench-control.py` drives
the app via `--control-socket`, waits for a settled window, warns if an A/B binary basename
differs from `nx2emu` (which would split driver shader caches), and optionally captures Linux `perf`
profiles (demangled via `c++filt` and including JIT block symbols via `NX2EMU_JIT_PERFMAP=1`),
reference screenshots (`--ref-screenshot`), live `gpu_accuracy` toggle checks (`--verify-accuracy`),
and guest PC disassembly (`--jit-dump-pc`):

```text
python3 tools/bench-control.py --ab /path/to/baseline/nx2emu target/release/nx2emu \
  --rom path/to/game.nx --rounds 2 --no-gpu-profile
```

Set `NX2EMU_JIT_DUMP_PC=0x...` (or pass `--jit-dump-pc 0x...`) to disassemble a single guest PC's
compiled x86-64 trace to stderr.

## The lab (`nx2emu-lab`)

`apps/nx2emu-lab` is built on `forge-lab` and provides unattended sweeps and interactive sessions:

```text
cargo build --release -p nx2emu-lab
target/release/nx2emu-lab identify path/to/games/
target/release/nx2emu-lab sweep path/to/games/ --seconds 60 --out local/lab
target/release/nx2emu-lab summary --out local/lab
target/release/nx2emu-lab pack local/batch --database ../nx2emu-compatibility --out local/lab
```

It opens `.nx` and `.nup` files strictly read-only, runs each title in an isolated subprocess with
a wall-clock timeout, refuses blocked titles (`forge_lab::data::BLOCKED`), and refuses to `pack`
builds stamped with `-dirty`. Interactive sessions are driven via `serve GAME --out DIR` and
`ask DIR/socket COMMAND...`.

## Documentation and rustdoc

All user and developer documentation is pure Markdown in `docs/` and rendered by emuforge.org
([how documentation is written](https://github.com/emuforge/harness/blob/main/guides/documentation.md)).
`forge-docs check .` (part of `tools/check.sh`) validates every page, link, and `SUMMARY.md` entry.
CI does not build rustdoc; to inspect API docs locally, run `cargo doc --workspace --no-deps --open`.
