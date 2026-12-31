# Releasing

What the repository's workflows build, and where it ends up. This page stays aligned with
`.github/workflows/ci.yml` and `.github/workflows/report.yml`.

## Pre-releases and stable releases

A push to `main` runs `ci.yml`, which calls `emuforge/forge`'s shared `emulator.yml` and
`emulator-release.yml` workflows (with `linux_arm64: true`, `linux_musl: true`, `macos: true`,
`macos_archs: arm64`, `macos_moltenvk: true`, `ios: true`, `ios_moltenvk: true`, and
`windows: true`). When every job passes, CI publishes a GitHub pre-release named by the
7-character commit SHA (`nx2emu-<commit>-...`).

Pushing a version tag (such as `0.1.0`) through `./harness release nx2emu <version> --yes`
publishes a stable release with clean filenames (`nx2emu-...`, omitting the commit SHA so
`/releases/latest/download/...` stays constant) and GitHub SLSA build provenance attestations.
Verify any downloaded release artifact with:

```text
gh attestation verify <file> --repo emuforge/nx2emu --signer-repo emuforge/forge
```

Update [Releases](releases.md) with a `## <version>` section on `main` and wait for `main` CI to
pass before cutting any version tag.

## Published artifacts

In the table below, `<prefix>` is `nx2emu-<commit>` on pre-releases from `main` (or
`nx2emu-<tag>` on pre-release tags containing `-`), and `nx2emu` on stable version tags.

| Platform | Artifact | Contents |
|---|---|---|
| Linux x86_64 (glibc 2.28+) | `<prefix>-x86_64-linux-glibc.AppImage` | Standalone `nx2emu` AppImage with `libnx2emu_libretro.so`, desktop entry, icon, and license texts |
| Linux x86_64 (glibc 2.28+) | `<prefix>-x86_64-linux-glibc.tar.gz` | Standalone `nx2emu` tarball with `libnx2emu_libretro.so` and license texts |
| Linux x86_64 (glibc 2.28+) | `<prefix>-x86_64-linux-libretro.zip` | Dual-export libretro + `forge-c` v0.2 core (`nx2emu_libretro.so`, `.info`, install script) |
| Linux x86_64 (glibc 2.28+) | `<prefix>-x86_64-linux-lab.tar.gz` | Unattended batch sweep runner (`nx2emu-lab`) |
| Linux aarch64 (glibc 2.28+) | `<prefix>-aarch64-linux-glibc.AppImage` | Standalone `nx2emu` AppImage with `libnx2emu_libretro.so` |
| Linux aarch64 (glibc 2.28+) | `<prefix>-aarch64-linux-glibc.tar.gz` | Standalone `nx2emu` tarball with `libnx2emu_libretro.so` |
| Linux aarch64 (glibc 2.28+) | `<prefix>-aarch64-linux-libretro.zip` | Dual-export libretro + `forge-c` v0.2 core (`nx2emu_libretro.so`, `.info`, install script) |
| Linux aarch64 (glibc 2.28+) | `<prefix>-aarch64-linux-lab.tar.gz` | Unattended batch sweep runner (`nx2emu-lab`) |
| Linux x86_64 (musl) | `<prefix>-x86_64-linux-musl.AppImage` | Standalone musl `nx2emu` AppImage with `libnx2emu_libretro.so` |
| Linux x86_64 (musl) | `<prefix>-x86_64-linux-musl.tar.gz` | Standalone musl `nx2emu` tarball with `libnx2emu_libretro.so` |
| Linux x86_64 (musl) | `<prefix>-x86_64-linux-musl-libretro.zip` | Dual-export musl libretro + `forge-c` v0.2 core (`nx2emu_libretro.so`, `.info`, install script) |
| Linux x86_64 (musl) | `<prefix>-x86_64-linux-musl-lab.tar.gz` | Unattended musl batch sweep runner (`nx2emu-lab`) |
| Linux aarch64 (musl) | `<prefix>-aarch64-linux-musl.AppImage` | Standalone musl `nx2emu` AppImage with `libnx2emu_libretro.so` |
| Linux aarch64 (musl) | `<prefix>-aarch64-linux-musl.tar.gz` | Standalone musl `nx2emu` tarball with `libnx2emu_libretro.so` |
| Linux aarch64 (musl) | `<prefix>-aarch64-linux-musl-libretro.zip` | Dual-export musl libretro + `forge-c` v0.2 core (`nx2emu_libretro.so`, `.info`, install script) |
| Linux aarch64 (musl) | `<prefix>-aarch64-linux-musl-lab.tar.gz` | Unattended musl batch sweep runner (`nx2emu-lab`) |
| Android arm64 | `<prefix>-arm64-android.apk` | Signed Android APK (`org.emuforge.nx2emu`) |
| Android arm64 | `<prefix>-arm64-android-libretro.zip` | Dual-export Android libretro + `forge-c` v0.2 core (`nx2emu_libretro_android.so` and `.info`) |
| macOS arm64 (Apple Silicon) | `<prefix>-arm64-macos.zip` | Ad-hoc signed `nx2emu.app` bundle (macOS 12+) with `libnx2emu_libretro.dylib`, bundled `libMoltenVK.dylib`, and `packaging/macos/nx2emu.entitlements` |
| macOS arm64 (Apple Silicon) | `<prefix>-arm64-macos-libretro.zip` | Dual-export macOS libretro + `forge-c` v0.2 core (`nx2emu_libretro.dylib`, `.info`, install script) |
| iOS arm64 | `<prefix>-arm64-ios.ipa` | Ad-hoc iOS IPA with bundled `MoltenVK.framework` |
| iOS arm64 | `<prefix>-arm64-ios-core.zip` | Embedded iOS `nx2emu_core.framework` (from `apps/nx2emu-libretro`) |
| Windows x86_64 | `<prefix>-x86_64-windows.zip` | Portable `nx2emu/nx2emu.exe` folder (static MSVC CRT) with `nx2emu_libretro.dll` |
| Windows x86_64 | `<prefix>-x86_64-windows-libretro.zip` | Dual-export Windows libretro + `forge-c` v0.2 core (`nx2emu_libretro.dll`, `.info`, install script) |
| Checksums | `SHA256SUMS` | SHA-256 checksums for every published artifact |
| CI report | `ci-report.json` | Attached by `report.yml` after `ci.yml` finishes |
| Provenance | GitHub attestations | Signed SLSA build provenance for `dist/*`, verified via `gh attestation verify` |

Because `nx2emu` is a native Vulkan 1.3 / JIT live core with no `apps/nx2emu-wasm` crate,
`emulator-release.yml` skips WebAssembly (`wasmemu`) packaging while publishing standalone apps,
dual-export `-libretro.zip` archives (carrying both `retro_*` and `emuforge_*`), iOS
`nx2emu_core.framework`, and Linux `-lab.tar.gz` archives.

## emuforge ecosystem distribution

- **Standalone (`nx2emu`):** Includes `forge-app`'s shared mini-frontend in-game pause menu (16
  languages with OS locale detection, DPI-aware landscape and portrait layouts,
  mouse/keyboard/gamepad/touch navigation, and categorized display, audio, core, controls, and
  touch settings).
- **[emuforge frontend](https://emuforge.org/frontend/):** Downloads SHA-256-verified `forge-c`
  cores (`-libretro.zip` / `-ios-core.zip`) from GitHub releases on demand and shares console saves
  with standalone builds.
- **[emuserver](https://emuforge.org/server/):** Self-hosted library server that runs the native
  `forge-c` core on the server to stream Switch 2 games to any browser (using zero-copy
  external-memory / DMA-BUF presentation where supported), pairs with the `emuforge` app for native
  playback, and syncs saves across devices. Browser play uses `emuserver` streaming rather than a
  WebAssembly core.

## Local release builds

With a sibling checkout of `emuforge/forge` at `../forge`, every release package can be built and
smoke-tested locally (nothing is uploaded or pushed):

```text
# Linux glibc (x86_64 or aarch64, matching host architecture)
../forge/release/build-linux.sh .
../forge/release/check-linux.sh nx2emu target/release-linux/dist "$(git rev-parse --short=7 HEAD)-local"

# Linux musl
LIBC=musl ../forge/release/build-linux.sh .
LIBC=musl ../forge/release/check-linux.sh nx2emu target/release-linux-musl/dist "$(git rev-parse --short=7 HEAD)-local"

# Android arm64 (requires ANDROID_HOME)
../forge/release/build-android.sh . "$(git rev-parse --short=7 HEAD)-local"

# macOS (run on Apple Silicon macOS with Homebrew molten-vk)
ARCHS=arm64 MOLTENVK=brew ../forge/release/build-macos.sh .

# Windows (run on Windows in Git Bash / MSYS2 with cmake and nasm installed)
../forge/release/build-windows.sh .
```

## Workflows

| Workflow | Runs on | Does |
|---|---|---|
| `ci.yml` | pull requests, pushes to `main`, version tags | calls `emuforge/forge`'s `emulator.yml` (format, clippy, tests, bins, agnostic check, cargo-deny, `forge-docs`) and `emulator-release.yml` (`linux_arm64: true`, `linux_musl: true`, `macos: true`, `macos_archs: arm64`, `macos_moltenvk: true`, `ios: true`, `ios_moltenvk: true`, `windows: true`) |
| `report.yml` | completion of `ci.yml` | calls `emuforge/forge`'s `build-report.yml` to attach `ci-report.json`, notify Discord, and refresh the hub and site |
