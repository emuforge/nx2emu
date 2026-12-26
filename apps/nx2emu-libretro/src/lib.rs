//! Switch 2 emulator dual-export shared library exporting both libretro (`retro_*`)
//! and emuforge's C API (`emuforge_*`, `forge-c` v0.2) with embedded controller assets
//! and canonical `.nx`/`.nup` game identification.

forge_libretro::export!(nx2emu::CORE);
forge_c::export!(nx2emu::CORE, nx2emu::ASSETS);

#[cfg(test)]
mod tests;
