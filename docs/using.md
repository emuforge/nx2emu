# Using nx2emu

## Starting a game

nx2emu opens `.nx` and `.nup` files directly without unpacking them, and only reads the file.
Loose folders, `.nsp`, `.xci`, and `.nca` files are refused, and there is no decryption or key
handling code. No console firmware, key file, or system font is needed.

- **File picker:** start `nx2emu` with no game path.
- **Command line:** `nx2emu path/to/game.nx [options]`

The window opens immediately after reading the container header and shows live pre-game startup
progress while Vulkan initializes, the disk shader cache is read and built (with a progress bar and
pipeline counts), and the game loads into memory. Until the game's first frame arrives, the window
keeps showing the active startup step and elapsed time. When a shader pipeline blocks drawing for
more than two seconds during gameplay, a status line appears under the last picture. Compiled
shaders and driver pipeline caches are saved in the data folder for subsequent starts.

| Option | Effect |
|---|---|
| `--data-dir DIR` | Use a custom data folder |
| `--fullscreen` | Start in full screen and save the setting |
| `--volume N` | Set output volume for this run (`0` to `100`) |
| `--log LEVEL` | Set log level: `off`, `error`, `warn`, `info` (default), `debug`, `trace` |
| `--frames N` | Exit automatically after `N` presented pictures |
| `--screenshot-at N`, `--screenshot-dir DIR` | Save a screenshot at picture `N`, and set the screenshot folder |
| `--control[=PATH]` | Open a control socket for external automation |
| `--core` | Run as a JSON stdio core for front ends (no game on argv, no menu) |
| `--install-desktop` | Install the Linux `.desktop` entry and icon into `~/.local/share` |
| `--install-libretro DIR` | Install the bundled dual-export libretro library and `.info` into `DIR` |
| `--version`, `--help` | Print version information or all command-line options |

Exit codes are `0` on normal exit, `1` when the game failed to open or start, `2` on invalid
command-line arguments, and `3` when the running machine stopped with an error. Error details are
printed to standard error and shown in the window when a game was running.

## Controls

Player 1 is bound to the keyboard and the first gamepad; players 2 through 4 use additional
gamepads, hot-plugged at any time. The **Controls** page in the menu remaps every button and axis
while a game is running. On mobile platforms, `forge-app` provides portrait and landscape touch
overlays matching the Switch 2 controller layout.

### Hotkeys

| Key | Action |
|---|---|
| `F1`, `Escape`, or gamepad `Guide` | Open or close the menu overlay (pauses the console and its clock) |
| `F11`, `Alt+Enter`, or double-click | Toggle full screen |
| `F12` | Save a screenshot |

### Controller buttons and axes

nx2emu exposes 16 digital buttons and 4 analog stick axes (`left_x`, `left_y`, `right_x`,
`right_y`), mapped by physical position on standard gamepads (so `A` is East and `B` is South):

| Console control | Mapping name | Gamepad (by position) | Default keyboard |
|---|---|---|---|
| A, B, X, Y | `a`, `b`, `x`, `y` | East, South, North, West | `X`, `Z`, `V`, `C` |
| Left stick press, Right stick press | `left_stick`, `right_stick` | `L3`, `R3` | `F`, `H` |
| L, R | `l`, `r` | `L1`, `R1` (shoulders) | `1`, `2` |
| ZL, ZR | `zl`, `zr` | `L2`, `R2` (triggers) | `Q`, `E` |
| Plus, Minus | `plus`, `minus` | `Start`, `Select` | `Enter`, `Backspace` |
| D-pad | `left`, `up`, `right`, `down` | D-pad | Arrow keys |
| Left stick | `left_stick_left`/`right`/`down`/`up` | Left stick (`left_x`, `left_y`) | `W A S D` |
| Right stick | `right_stick_left`/`right`/`down`/`up` | Right stick (`right_x`, `right_y`) | `I J K L` |

There are no savestate hotkeys, no fast-forward toggle, and no rewind buffer (nx2emu is a live
core). **Reset game** in the menu shuts down and restarts the console.

## In-game pause menu and settings

Pressing `F1`, `Escape`, or the gamepad `Guide` button opens `forge-app`'s shared mini-frontend
in-game pause menu (pausing the console and its clock). The overlay supports 16 languages with
automatic OS locale detection, DPI-aware landscape and portrait layouts, full mouse, keyboard,
gamepad, and touch navigation, and categorized **Display**, **Audio**, **Core**, **Controls**, and
**Touch** settings.

Alongside `forge-app`'s standard display, audio, and touch settings (full screen, aspect ratio,
integer scaling, VSync, on-screen FPS, volume, language, touch layout), `apps/nx2emu` defines 8
core settings in a single flat list:

| Setting key | Menu label | Values (default bold) | Applies | Scope | Menu visibility |
|---|---|---|---|---|---|
| `render_scale` | Resolution | `1/2`, `3/4`, **Native**, `1.5x` | After reset | All games | Hidden (fixed to `Native` in standalone) |
| `docked` | Console in its dock | Off, **On** | Live | Per game | Shown |
| `fps_limit` | FPS limit | **Off**, `30`, `40`, `60` | Live | Per game | Shown |
| `anisotropy` | Anisotropic filter | **Automatic**, `Game`, `2x`, `4x`, `8x`, `16x` | After reset | All games | Shown |
| `texture_compression` | Texture compression | `Off`, **BC3** | After reset | All games | Hidden (`BC3` used under 20 GiB VRAM) |
| `memory_use` | Graphics memory | **Normal**, `High` | After reset | All games | Shown |
| `async_shaders` | Don't wait for shaders | Off, **On** | After reset | All games | Shown |
| `gpu_accuracy` | GPU accuracy | `Normal`, **High** | Live | Per game | Shown |

Notes on individual settings:

- **Console in its dock (`docked`):** On runs the game in TV mode; Off switches to handheld mode
  (capped at `1920x1080` in the display compositor). Toggling this live notifies the applet
  operation mode immediately; a title may show black briefly while resizing swapchains.
- **FPS limit (`fps_limit`):** Caps presentation rate in `nx2-gpu`'s `Display` pacer (`Off` leaves
  pacing to the game's own presentation interval).
- **Anisotropic filter (`anisotropy`):** `Automatic` follows the game at native scale and increases
  filtering above native; `Game` always follows the sampler; `2x` to `16x` overrides the sampler.
- **Graphics memory (`memory_use`):** `Normal` (conservative) leaves headroom for the host desktop;
  `High` (aggressive) allows the renderer to retain more GPU memory before evicting caches.
- **Don't wait for shaders (`async_shaders`):** When On, draws whose graphics pipeline is still
  compiling are skipped briefly instead of stalling gameplay; when Off, every draw waits for its
  pipeline.
- **GPU accuracy (`gpu_accuracy`):** `High` (default) waits for the host GPU before releasing sync
  fences so dynamic per-frame buffers are never overwritten mid-frame; `Normal` allows empty sync
  fences to complete inline for lower overhead when a title does not require strict fence timing.
- **Hidden settings (`render_scale`, `texture_compression`):** Both exist in `SETTINGS` and in
  `nx2-core`, but `shows_setting` currently hides them in standalone mode while non-native
  rescaling edge cases are resolved and because cards under 20 GiB VRAM always recompress ASTC to
  BC3. Both remain directly configurable via `nx2emu-dev` ([Development](development.md)).

## Data folder

On Linux, the default data folder is `$XDG_DATA_HOME/nx2emu` (or `~/.local/share/nx2emu`). On
macOS and Windows, `forge-app` uses the standard per-user application data location (overrideable
with `--data-dir DIR`).

| Path | Contents |
|---|---|
| `settings.txt`, `controls.txt` | Global settings and button mappings (defaults used if absent) |
| `games/` | Per-game settings overrides |
| `saves/<program>/` | Atomic per-title console saves ([Saves](hw/saves.md)) |
| `screenshots/` | Saved PNG/JPEG screenshots |
| `programs/<program>/` | Persistent shader translations and driver pipeline cache (safe to delete) |

On Linux (non-Android), nx2emu also isolates NVIDIA's driver shader disk cache before loading
Vulkan by setting `__GL_SHADER_DISK_CACHE_PATH` to `$XDG_CACHE_HOME/nx2emu/nvidia` (or
`~/.cache/nx2emu/nvidia`) and `__GL_SHADER_DISK_CACHE_SIZE` to 10 GiB, unless either environment
variable is already set by the user.

## Platforms

- **Linux (`x86_64` and `aarch64`, glibc 2.28+ and musl):** Primary desktop platform. Requires a
  Vulkan 1.3 GPU and driver (missing device features or extensions are reported clearly per card).
  Uses the native x86-64 JIT (requiring BMI1, BMI2, LZCNT, SSE4.2, PCLMULQDQ, AVX2, FMA, and F16C)
  or ARM64-on-ARM64 passthrough JIT, 4 KiB fastmem (`nx2-mem`), L3 CCD thread pinning, and
  zero-copy external-memory frame sharing (`Screen::share`) when the window and renderer run on the
  same Vulkan device.
- **macOS (`arm64`, Apple Silicon, macOS 12+):** Runs natively with the ARM64-on-ARM64 passthrough
  JIT (`MAP_JIT`), an exact 4 KiB inline Soft-TLB over contiguous guest RAM (`nx2-mem` Mach VM
  backing), and Vulkan over bundled MoltenVK (`libMoltenVK.dylib`) with Metal portability handling.
- **Windows (`x86_64`, MSVC):** Requires a Vulkan 1.3 GPU and driver. The portable release ships
  with the static MSVC CRT. Note: the x86-64 JIT and fastmem backends are currently Linux-only, so
  Windows runs the A64 interpreter (`nx2-cpu`) and safe memory backend (`nx2-mem::slow`) until a
  Windows JIT/fastmem backend is added.
- **Android (`arm64-v8a`):** Uses the ARM64-on-ARM64 passthrough JIT, 4 KiB AArch64 fastmem,
  Vulkan 1.3, and `forge-app` touch controls.
- **iOS (`arm64`):** Packaged as an ad-hoc IPA with bundled `MoltenVK.framework` (plus an embedded
  `nx2emu_core.framework` for front ends), running the A64 interpreter (`nx2-cpu`) and safe memory
  backend (`nx2-mem::slow`) over MoltenVK with `forge-app` touch controls.

## emuforge ecosystem, libretro, and `forge-c` (`nx2emu-libretro`)

In addition to standalone `nx2emu`, `apps/nx2emu-libretro` dual-exports both the libretro API
(`retro_*`) and the emuforge C ABI (`forge-c` v0.2, `emuforge_*`) from a single shared library
(`libnx2emu_libretro.so` on Linux, `nx2emu_libretro_android.so` on Android,
`libnx2emu_libretro.dylib` on macOS, `nx2emu_libretro.dll` on Windows, and `nx2emu_core.framework`
on iOS):

- **[emuforge frontend](https://emuforge.org/frontend/):** Multi-system desktop and mobile app
  that downloads SHA-256-verified `forge-c` cores on demand and shares saves with standalone
  builds.
- **[emuserver](https://emuforge.org/server/):** Self-hosted library server that streams Switch 2
  games from the server to any browser (with zero-copy external-memory / DMA-BUF presentation
  where supported), pairs with the `emuforge` app for native playback, and syncs saves across
  devices.
- **Libretro front ends:** Load `nx2emu_libretro` directly (for example in RetroArch). From a
  packaged standalone build, install the core and its `.info` into a libretro cores directory with:

```text
nx2emu --install-libretro /path/to/retroarch/cores
```

The dual-export library embeds:

- the brand-free Switch 2 controller SVG (`assets/controller/nx2emu-controller.svg`),
- the 16-button, 2-stick normalized layout TOML (`assets/controller/nx2emu-layout.toml`),
- the application icon PNG, and
- canonical title identification (`identify`) for `.nx` and `.nup` files.

Because nx2emu is a native multi-threaded Vulkan 1.3 / JIT core, there is no WebAssembly
(`wasmemu`) build; browser play is supported via `emuserver` streaming.
