# nx2emu: rules for agents and humans

nx2emu is a Nintendo Switch 2 emulator core in Rust, part of
[emuforge](https://emuforge.org). Start from the
[harness](https://github.com/emuforge/harness): it has
[the ten commandments](https://github.com/emuforge/harness/blob/main/guides/commandments.md)
that every core keeps, the
[spec](https://github.com/emuforge/harness/blob/main/guides/spec.md) every
emulator meets, the
[rules](https://github.com/emuforge/harness/blob/main/guides/rules.md), how an
emulator is
[ported](https://github.com/emuforge/harness/blob/main/guides/porting.md), and
how it is tested with
[movies](https://github.com/emuforge/harness/blob/main/guides/movies.md), and how
[cores and front ends](https://github.com/emuforge/harness/blob/main/guides/frontends.md)
work together. They all hold here. MUST, SHOULD and MAY are used as in RFC 2119.

- `docs/status.md` says what works, `docs/features.md` which features there are,
  `docs/using.md` how to run and configure it, `docs/releasing.md` what CI builds,
  `docs/savestates.md` the savestate layout, `docs/releases.md` the release notes
  for every version tag, and `ROADMAP.md` what comes next. Keep all of `docs/`
  (including `architecture.md` and `hw/*.md`) in sync with the code in the same
  piece of work (no HTML, no em dashes, no per-game compatibility counts, verified
  with `forge-docs check .`), and update `docs/releases.md` on `main` before
  cutting any release
  ([documentation](https://github.com/emuforge/harness/blob/main/guides/documentation.md)).
- `ATTRIBUTION.md` names what this derives from. Nothing is ported before its
  license was checked and it is there. The base is source code and a test, and
  its project is not contacted.

## Code

- Every crate and app has `#![forbid(unsafe_code)]` except four audited low-level crates:
  `nx2-mem` (host mappings of guest memory), `nx2-jit` (running generated code),
  `nx2-vk` (Vulkan), and `nx2-render` (Vulkan renderer, VMA, and mapped staging memory),
  plus `apps/nx2emu-libretro` (dual libretro / `forge-c` C ABI export) and Android's
  `activity` glue in `apps/nx2emu`. Each `unsafe` block says why it is sound.
- `crates/nx2-core` is a core that others build on, through emuforge's own
  interface. It has no code for libretro or any other front end. Its settings are
  data. A game can be unloaded and another loaded, and several cores can run at
  once.
- It is published as one binary for each platform: standalone, `--core`, a library
  with the C API, and a libretro core. How it is started decides which. The modes
  the app's [basics](https://github.com/emuforge/harness/blob/main/guides/frontends.md#the-basics),
  the menu, the wrapping and the button mapping are forge's, and nx2emu has none of its own.
  The core only gives its controllers and
  their default mapping, as data. The menu overlay is on in standalone mode only.
- The core has the
  [base](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-base)
  and stays pure. If it is a stepped core, that has rewind and fast forward, from
  forge. Anything else (HD textures, shaders, frame rate changes, cheats) is an
  [extra](https://github.com/emuforge/harness/blob/main/guides/commandments.md#extras):
  welcome as an optional crate that plugs in, here in `extras/<name>` or elsewhere.
  Nothing in `crates/` depends on it. One that an owner adds is a workspace member that
  the app has through a Cargo feature that is on by default, and is in every build that is
  published; any other has its own workspace and lock file.
- There is one
  [standard build](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-standard-build),
  and its speed is measured automatically. No Cargo feature or environment
  variable may change what the core does or how fast it is; the app's features for
  extras only leave an extra out. **Switches that development
  or sweeps need are kept.** They are off by default, documented with the tests, and
  in no build that is published or measured.
- It is a live core with its own threads and pace (`Pace::Own`), as xbemu is: no rewind and no movies.
  The core reads no environment variable, and the clock and files come from its host.
- Games are `.nx` and `.nup` files. Loose folders, NSP, XCI and NCA are refused, and there is no code for keys.
- Native JIT and fastmem backends target Linux (`x86_64` and `aarch64`), Android
  (`aarch64`), and macOS Apple Silicon (`aarch64`), with safe interpreter and memory
  fallbacks on Windows (`x86_64`), iOS (`arm64`), and other hosts; host-specific code
  sits behind `nx2_cpu::Cpu` and `nx2-mem`.
- An unknown call is logged once with its name and number, and never answered with silent success. `--strict` stops there.
- Savestates use forge's `forge-state`. Each section has a version, and older ones are
  still read. A test records each layout.
- Emulate the hardware. Never recognise a game to treat it specially: no title ID, build ID, shader hash or
  pattern of a game's code decides anything. `tools/agnostic.sh` refuses them in `crates/`.
- **What the console itself runs is ours.** No BIOS, boot ROM or firmware is needed, shipped or
  used in a test; our replacement is part of the core. The original can be watched, never read:
  from a dump of a developer's own console, in the developer program behind the `firmware`
  feature, with forge's `forge-firmware`
  ([how](https://github.com/emuforge/harness/blob/main/guides/firmware.md)). It is never disassembled,
  none of its bytes are in the repository, and every change to the replacement says what was seen.
- A comment says what a behavior rests on (the base, a hardware test, a document). What is a guess, there or
  in the base, is called a guess in the code and in `docs/status.md`.
- `//!` on every module and `///` on every public item. Comments say what is
  true now, not how it came to be.

## Tests

- Named as a sentence that must be true. A fix has a test that fails without it.
  No test is weakened to make a check pass.
- A ported part is done when it agrees with the base: traces, hashes of the
  picture, and movies. Test programs are in git only with a license that
  allows it, which goes beside them.
- A test that needs a person's own game passes, with a printed note, when it is
  not there.

- The port is
  [compared with its base](https://github.com/emuforge/harness/blob/main/guides/playbooks/compare-with-base.md),
  and the app is
  [tested as a player sees it](https://github.com/emuforge/harness/blob/main/guides/playbooks/test-app.md).

## Interactive profiling and optimization loop

Real gameplay hotspots often differ sharply from title screens and idle scenes. When optimizing
live gameplay performance with a player at the keyboard, use the repeatable playtest-and-profile
loop backed by `tools/profile-play.sh`:

1. **Build the standard release binary:** `cargo build --release --bin nx2emu`.
2. **Launch with profiling hooked in:** run `tools/profile-play.sh path/to/game.nx --out DIR`.
   This wraps the release binary with `NX2EMU_TIMES` (frame timestamps), `NX2EMU_GPU_PROFILE=1`
   (scheduler submits, render pass end callers, follower drains, fence decisions, split waits, and
   pipeline build summaries; zero cost when unset), live per-thread CPU sampling (`top -H`), host
   GPU metrics (`nvidia-smi`), and `perf record`. Pass `--frame-trace` only when per-pass GPU
   hardware timestamps are needed (it disables unlent `GPURender`).
3. **Let the player play:** the player plays normally through the demanding scenes and closes the
   window when finished; no manual start/stop timing is needed.
4. **Analyze the generated report:** inspect `DIR/report.txt` (and `DIR/perf.data` sliced to the
   gameplay window if needed) to separate host GPU limits, guest CPU limits, single-thread CPU
   ceilings (`graphics`, `draws`, `GPURender`), render pass breaks, submission churn, and
   synchronization or follower drains.
5. **Apply game-agnostic fixes, verify, and repeat:** implement architectural improvements (never
   title-specific workarounds), verify with `tools/check.sh`, commit verified local milestones,
   rebuild release, and hand the new build back to the player to playtest and re-measure.

## Working

- What knows no console and the next emulator needs is made in forge or the
  harness, in the same piece of work, and not here.
- Commit each milestone as it is built (scaffold and license, CPU/bus, each
  hardware subsystem with its `docs/hw/` page, BIOS or firmware replacement,
  app/lab/packages, playtest fixes, and each optimization pass) once its tests
  pass. Never squash or bundle the build into a single commit.
- `tools/check.sh` (format, clippy, tests, bins, agnostic, licenses, markdown) MUST pass
  in full before every push or release. Never work around a failing workspace test by running a
  subset of crates or treating a flaky/host failure as acceptable to push past: diagnose and fix
  every failing test first, and say which checks ran and which did not.
- Documentation and comments describe what is there, without diaries.
- No AI attribution lines in commits. No comparison with another project.
