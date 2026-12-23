# Test containers

Small `.nx` files with made-up contents. No game, key or console data is in them, and no program that runs.
All are copied unchanged from [Lichii](https://github.com/zortos293/Lichii) at commit `3fe63813e4`,
`src/tests/core/nx_fixtures`. The README there says how they were made.

- `lichii_synthetic.nx`, `standalone_update.nx`, `native_external_base.nx` and `native_embedded_update.nx` are
  Lichii's own (GPL-3.0-or-later).
- All others are the conformance files of [nxformat](https://github.com/fab918/nxformat) 1.0.0 by fab918, under
  the MIT license in [LICENSE-nxformat](../../LICENSE-nxformat).

`src/nx/tests.rs` lists which of them are accepted, which are refused, and which are refused once their data is
read. The outcome for nxformat's files is the one that nxformat gives for them.
