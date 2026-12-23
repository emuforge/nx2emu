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
  piece of work, and update `docs/releases.md` on `main` before cutting any
  release ([documentation](https://github.com/emuforge/harness/blob/main/guides/documentation.md)).
- `ATTRIBUTION.md` names what this derives from. Nothing is ported before its
  license was checked and it is there. The base is source code and a test, and
  its project is not contacted.

## Code

- Every crate has `#![forbid(unsafe_code)]` but three: `nx2-mem` (host mappings of guest memory),
  `nx2-jit` (running generated code) and `nx2-vk` (Vulkan). Each `unsafe` block there says why it is sound.
- `crates/nx2emu-core` is a core that others build on, through emuforge's own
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
- Hosts are x86-64 for now, and host-specific code sits behind one interface.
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

## Working

- What knows no console and the next emulator needs is made in forge or the
  harness, in the same piece of work, and not here.
- Commit each milestone as it is built (scaffold and license, CPU/bus, each
  hardware subsystem with its `docs/hw/` page, BIOS or firmware replacement,
  app/lab/packages, playtest fixes, and each optimization pass) once its tests
  pass. Never squash or bundle the build into a single commit.
- `tools/check.sh` MUST pass before every push. Say which checks ran, and which
  did not.
- Documentation and comments describe what is there, without diaries.
- No AI attribution lines in commits. No comparison with another project.
