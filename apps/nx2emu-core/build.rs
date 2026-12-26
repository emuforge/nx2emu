//! Linker flags for `nx2emu-core` cdylib builds.
//!
//! `glycin-ng-rav1d`'s x86-64 NASM routines reference `#[no_mangle]` Rust lookup
//! tables (`dav1d_*`) via PC-relative (`R_X86_64_PC32`) relocations. On ELF
//! shared libraries (`-shared`), binding internal symbols symbolically lets lld
//! and GNU ld resolve those relocations inside the `cdylib` without requiring
//! GOT indirection.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if matches!(target_os.as_str(), "linux" | "android" | "freebsd" | "netbsd" | "openbsd") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-Bsymbolic");
    }
}
