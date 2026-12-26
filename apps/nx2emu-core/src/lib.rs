//! Switch 2 emulator shared library exporting emuforge's C API (`forge-c` v0.2).
//!
//! Exports only `emuforge_*` symbols via [`forge_c::export!`] (Switch 2 is a
//! live `Pace::Own` core). All emulation logic and assets live in [`nx2emu`].

forge_c::export!(nx2emu::CORE, nx2emu::ASSETS);

#[cfg(test)]
mod tests;
