//! Linker flags for `nx2emu-libretro` ELF `cdylib` builds (Linux and Android).
//!
//! `glycin-ng-rav1d`'s assembly routines (x86-64 NASM and AArch64 NEON)
//! reference `#[no_mangle]` Rust lookup tables (`dav1d_*`) via PC-relative
//! relocations. On ELF shared libraries (`-shared`), binding internal symbols
//! symbolically lets lld and GNU ld resolve those relocations inside the
//! `cdylib` without requiring GOT indirection.
#![forbid(unsafe_code)]

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if matches!(target_os.as_str(), "linux" | "android") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-Bsymbolic");
    }
}
