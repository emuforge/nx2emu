//! nx2emu's standalone mode on the desktop: all of it is the library's.
#![forbid(unsafe_code)]

#[cfg(not(target_os = "android"))]
fn main() -> std::process::ExitCode {
    nx2emu::main()
}

/// Android starts the library (`android_main`), not a desktop binary.
#[cfg(target_os = "android")]
fn main() {}
