# nx2emu

A Nintendo Switch 2 emulator core in Rust, part of [emuforge](https://emuforge.org). These pages are built from
the `docs/` folder of the repository at `main`. Per-game test results live in the
[compatibility database](https://emuforge.org/emulators/nx2emu/compatibility/), never here.

## Using and building

- **[Using nx2emu](using.md)**: running games, controls, settings, data directory, and platform notes.
- **[Status](status.md)**: what subsystems and apps are implemented, commandments remaining, and known gaps.
- **[Features](features.md)**: emuforge base features, console hardware coverage, and optional extras.
- **[Development](development.md)**: building, `tools/check.sh`, tests, and developer tools.
- **[Releasing](releasing.md)**: CI workflows, published artifacts per platform, and local release builds.
- **[Releases](releases.md)**: release notes for versioned releases.

## Design

- **[Architecture](architecture.md)**: crates, timing, clocks, synchronization, and how parts talk.
- **[Savestates](savestates.md)**: versioned `forge-state` sections, save/load protocol, and versioning rules.
- **[How it was made](how-it-was-made.md)**: owner decisions, agent work, build order, and verification caveats.

## Hardware and formats

- **[The hardware](hw/README.md)**: a page for each major part of the console and its formats.

License: `GPL-3.0-or-later`. Full credits are in [Attribution](../ATTRIBUTION.md).
