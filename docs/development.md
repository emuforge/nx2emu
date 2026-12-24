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

Without `--no-drawing` the run ends at the first command list, and shows its first 32 words. With it, semaphores are
released and waited for, and syncpoints go up. Drawing, copies, dispatches and the engines' macros are left out, and
the results of queries are zero. At the end it says how much was left out for each engine class. Something that it does not
understand is written once.
What dispatches would write when they are done is a guess: a semaphore in the second page of a
range of two pages is written to the first page too.

## The lab (`nx2emu-lab`)

Document how to run `nx2emu-lab` (`sweep`, `summary`, `steady`, `identify`) and what identifies a
title in `apps/nx2emu-lab/games.tsv` once the lab exists.

## This documentation

It is the Markdown in `docs/`, and emuforge.org makes the pages. The harness says
[how it is written](https://github.com/emuforge/harness/blob/main/guides/documentation.md), and
`forge-docs check .` (part of `tools/check.sh`) validates every page and link.
