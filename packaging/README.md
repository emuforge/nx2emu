# packaging

What a platform's release needs beyond the binary, one folder per platform.

- `android/`: the app icon (`icon.png`) and adaptive icon background color
  (`background`). `forge`'s `tools/android-apk.sh` and `release/build-android.sh`
  package the APK.
- `linux/`: the AppImage's Freedesktop desktop entry (`nx2emu.desktop`) and
  256x256 PNG icon (`nx2emu.png`). `forge`'s `release/build-linux.sh` puts them
  together.
- `macos/`: the hardened-runtime entitlements (`nx2emu.entitlements`, granting
  `com.apple.security.cs.allow-jit` for Apple Silicon `MAP_JIT` in `nx2-jit`).
  `forge`'s `release/build-macos.sh` generates `Info.plist` and packages
  `nx2emu.app` into a `.zip`.
