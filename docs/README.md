# nx2emu

A Nintendo Switch 2 emulator core in Rust, part of [emuforge](https://emuforge.org). These pages
are built from the `docs/` folder of the repository at `main`. Per-game test results live in the
[compatibility database](https://emuforge.org/emulators/nx2emu/compatibility/), never here.

## Using and building

- **[Using nx2emu](using.md)**: running games, controls, settings, data directory, platforms, and `forge-c` core usage.
- **[Status](status.md)**: implemented console subsystems and apps, commandments remaining, and known gaps.
- **[Features](features.md)**: emuforge base features, console hardware coverage, and optional extras.
- **[Development](development.md)**: building, `tools/check.sh`, `nx2emu-dev`, tests, and cross-platform prerequisites.
- **[Releasing](releasing.md)**: CI workflows, published artifacts per platform, attestations, and local release builds.
- **[Releases](releases.md)**: release notes for versioned releases.

## Design

- **[Architecture](architecture.md)**: crates, apps, clocks, multi-thread GPU pipeline, L3 pinning, and how parts meet.
- **[Performance](performance.md)**: optimization architecture, equivalence verification, and trace/boot benchmark commands.
- **[Savestates](savestates.md)**: current live-core status and planned `forge-state` design.
- **[How it was made](how-it-was-made.md)**: owner decisions, agent work, build order, 1:1 port methodology, and caveats.

## Hardware and formats

- **[The hardware](hw/README.md)**: a page for each major part of the console and its formats.

License: `GPL-3.0-or-later`. Full credits are in [Attribution](../ATTRIBUTION.md).
