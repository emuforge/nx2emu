# nx2emu

A Nintendo Switch 2 emulator core in Rust, part of [emuforge](https://emuforge.org). These pages
are built from the `docs/` folder of the repository at `main`. Per-game test results live in the
[compatibility database](https://emuforge.org/emulators/nx2emu/compatibility/), never here.

## Ways to play

nx2emu opens `.nx` and `.nup` files directly with no console firmware, keys, or system fonts:

- **Standalone (`nx2emu`):** Desktop (Linux, macOS Apple Silicon, Windows), Android, and iOS app
  featuring `forge-app`'s shared mini-frontend in-game pause menu (16 languages with OS locale
  detection, DPI-aware landscape and portrait layouts, mouse/keyboard/gamepad/touch navigation, and
  categorized display, audio, core, controls, and touch settings).
- **[emuforge frontend](https://emuforge.org/frontend/):** Multi-system desktop and mobile app
  downloading SHA-256-verified `forge-c` cores on demand and sharing saves with standalone builds.
- **[emuserver](https://emuforge.org/server/):** Self-hosted library server that streams Switch 2
  games from the server to any browser (with zero-copy external-memory / DMA-BUF presentation where
  supported), pairs with the `emuforge` app for native playback, and syncs saves across devices.
- **Libretro:** `apps/nx2emu-libretro` dual-exports libretro (`retro_*`) and `forge-c` v0.2
  (`emuforge_*`) from one shared library.

Because `nx2emu` is a native Vulkan 1.3 / JIT core, there is no WebAssembly (`wasmemu`) build;
browser play is via `emuserver` streaming.

## Using and building

- **[Using nx2emu](using.md)**: running games, controls, settings, data directory, platforms, and ecosystem / `forge-c` core usage.
- **[Status](status.md)**: implemented console subsystems and apps, commandments remaining, and known gaps.
- **[Features](features.md)**: emuforge base features, console hardware coverage, and optional extras.
- **[Development](development.md)**: building, `tools/check.sh`, `nx2emu-dev`, `nx2emu-lab`, tests, and cross-platform prerequisites.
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
