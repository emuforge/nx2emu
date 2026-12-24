# Development

You need the Rust toolchain that `rust-toolchain.toml` names.

```
cargo build --release
cargo test --workspace
tools/check.sh          # everything CI runs; before every push
tools/check.sh clippy   # only one of its parts: format, clippy, tests, licenses or markdown
```

`tools/check.sh` also needs two tools:

```
cargo install --locked cargo-deny
cargo install --locked --git https://github.com/emuforge/forge forge-docs
```

## Playing

Document how to run `target/release/nx2emu` with a game file, its default controls, any console
settings in the menu, and how to build `nx2emu-libretro` and `nx2emu-wasm` once those crates exist.

## Without a window (`nx2emu-dev`)

Document only the subcommands, flags, and Cargo features that `nx2emu-dev` actually implements
(`run`, `core`, `verify`, `reload`, `shot`, and comparing two builds with `forge`'s
`tools/builds.py`). If this console has a BIOS, boot ROM, or firmware replacement and `nx2emu-dev`
implements the opt-in `firmware` Cargo feature (`--features firmware` with `compare`), document
that here per [the harness's firmware rules](https://github.com/emuforge/harness/blob/main/guides/firmware.md).

`nx2emu-dev boot FILE` runs a game without a picture:

| Option | What it does |
|---|---|
| `--strict` | ends at the first call that nothing answers |
| `--trace svc` | writes each system call and service call. They hold the game's own messages |
| `--seconds N` | ends after this time |
| `--no-drawing` | goes on after the first command list, with nothing drawn |
| `--threads` | writes at the end what each of the game's threads does or waits for, and its callers |
| `--handheld` | the console starts out of its dock |
| `--dock-at SECONDS` | puts the console into its dock, or takes it out, after this time |
| `--fps-limit N` | the most pictures a second that the game shows |
| `--vsync HZ` | how often the display refreshes, 60 by default. A game that counts refreshes runs at another speed with another number |

`boot FILE --frames FOLDER` and `replay TRACE --frames FOLDER` draw, and take the renderer's settings
([Using nx2emu](using.md#settings)):

| Option | Values, the default first |
|---|---|
| `--resolution` | `1`, `1/4`, `1/2`, `3/4`, `5/4`, `3/2`, `2` to `8`. A game that draws in 1920x1080 can need more than 8 GB of the card's memory from `3` on |
| `--anisotropy` | `auto`, `game`, `2`, `4`, `8`, `16` |
| `--textures` | `bc3`, `bc1`, `exact`. With `bc1` a texture has no colour where its alpha is below one half |
| `--memory` | `conservative`, `aggressive` |
| `--wait-for-shaders` | no value: each draw waits for its program. A replay always waits |

Without `--no-drawing` the run ends at the first command list, and shows its first 32 words. With it, the graphics
processor's front end runs the lists and their macros with a renderer that draws and computes nothing
([command lists](hw/graphics.md)). Counters, such as how many samples passed, read as 1. What it does not understand is
written once, and `--strict` does not stop there. At the end it says what was done and what channels wait for.

## The lab (`nx2emu-lab`)

Document how to run `nx2emu-lab` (`sweep`, `summary`, `steady`, `identify`) and what identifies a
title in `apps/nx2emu-lab/games.tsv` once the lab exists.

## This documentation

It is the Markdown in `docs/`, and emuforge.org makes the pages. The harness says
[how it is written](https://github.com/emuforge/harness/blob/main/guides/documentation.md), and
`forge-docs check .` (part of `tools/check.sh`) validates every page and link.
