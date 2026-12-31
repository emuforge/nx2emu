<p align="center">
  <img src="assets/logo/nx2emu-text.svg" alt="nx2emu" width="420">
</p>

A Nintendo Switch 2 emulator core in Rust, part of [emuforge](https://emuforge.org).

> **Alpha release (`0.1.0`):** `nx2emu` is under active development. Features, performance, and
> platform support are still evolving.

`docs/status.md` says what works today and what is still missing.

- **Documentation:** <https://emuforge.org/emulators/nx2emu/docs/>
- **What games do on it:** <https://emuforge.org/emulators/nx2emu/compatibility/>
- **To help,** with an agent or without, start from the
  [harness](https://github.com/emuforge/harness).

## Ways to play

nx2emu opens `.nx` and `.nup` files directly, with no console firmware, keys, or system fonts
required. You can run it across the emuforge ecosystem:

- **Standalone (`nx2emu`):** Desktop (Linux, macOS Apple Silicon, Windows), Android, and iOS app
  using `forge-app`'s shared mini-frontend in-game pause menu with 16 languages and OS locale
  detection, DPI-aware landscape and portrait layouts, mouse/keyboard/gamepad/touch navigation, and
  categorized display, audio, core, controls, and touch settings.
- **[emuforge frontend](https://emuforge.org/frontend/):** Multi-system desktop and mobile app
  that downloads SHA-256-verified `forge-c` cores on demand and shares saves with standalone
  builds.
- **[emuserver](https://emuforge.org/server/):** Self-hosted library server that streams Switch 2
  games from the server to any browser (with zero-copy external-memory / DMA-BUF presentation where
  supported), pairs with the `emuforge` app for native playback, and syncs saves across devices.
- **Libretro (`nx2emu-libretro`):** Dual-export shared library exposing both libretro (`retro_*`)
  and `forge-c` v0.2 (`emuforge_*`) APIs.

Because `nx2emu` is a native Vulkan 1.3 / JIT core, there is no WebAssembly (`wasmemu`) build;
browser play is supported through `emuserver` streaming.

nx2emu builds on the work of others, which `ATTRIBUTION.md` credits. You need your own games: none
are here, and please do not ask for any.

GPL-3.0-or-later (`COPYING`).
