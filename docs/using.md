# Using nx2emu

## Starting a game

nx2emu opens `.nx` and `.nup` files. The file is only read. No firmware, key file or font of the console is needed.

- **File dialog:** start `nx2emu` without arguments.
- **Command line:** `nx2emu path/to/game.nx [options]`

Until the game's first picture the window shows the game's name, the seconds since the start, and how many programs were
compiled for the graphics card. The game waits for each program that it uses for the first time. When one takes more than two
seconds, a line under the last picture says so. What was compiled is kept in the data folder for the
next start.

| Option | Effect |
|---|---|
| `--data-dir DIR` | Another data folder |
| `--fullscreen` | Starts in full screen and keeps the setting |
| `--volume N` | Volume for this run, `0` to `100` |
| `--log LEVEL` | `off`, `error`, `warn`, `info` (default), `debug`, `trace` |
| `--frames N` | Ends after `N` pictures |
| `--screenshot-at N`, `--screenshot-dir DIR` | Saves a screenshot at picture `N`, and where screenshots go |
| `--control[=PATH]` | A socket through which programs control the game |
| `--version`, `--help` | The version, and all options |

The status at the end is `0`, `1` when the game did not start, `2` when the command line is wrong, or `3` when the game
stopped with an error. The reason is on standard error, and in the window when the game ran.

## Controls

The first player has the keyboard and the first gamepad, the players 2 to 4 the next gamepads. The menu's **Controls** page
changes each button, also while a game runs.

| Key | Action |
|---|---|
| `F1`, `Escape`, or a gamepad's Guide button | Opens or closes the menu. The game stands still behind it |
| `F11`, `Alt+Enter`, or a double click | Full screen |
| `F12` | Saves a screenshot |

| Console | Gamepad, by position | Keyboard |
|---|---|---|
| A, B, X, Y | East, south, north, west | `X`, `Z`, `V`, `C` |
| L, R | Shoulder buttons | `1`, `2` |
| ZL, ZR | Triggers | `Q`, `E` |
| Plus, Minus | Start, Select | `Enter`, `Backspace` |
| Directions | D-pad | Arrow keys |
| Left stick, right stick | Sticks | `W A S D`, `I J K L` |
| Sticks pressed | Sticks pressed | `F`, `H` |

There are no savestates, no fast forward and no reset button. **Reset game** in the menu turns the console off and on.

## Settings

Besides forge-app's settings (full screen, aspect, integer scaling, VSync, FPS, volume):

| Setting | Values | Applies |
|---|---|---|
| Console in its dock | On (default): the game draws for a TV. Off: for the console's own screen, in fewer pixels. A game can show black for a second or two while it changes | At once, for this game |
| FPS limit | The most pictures a second: Off (default), 30, 40, 60 | At once, for this game |
| Resolution | The width and height that games draw in, against what they ask for: 1/2, 3/4, Native (default), 1.5x, 2x, 3x, 4x. Below Native, edges are rougher. Above it, more of the card's memory is used | After a reset, for all games |
| Anisotropic filter | Textures seen at an angle. Automatic (default): as the game asks, and more above Native. Game: as it asks. 2x to 16x: more than it asks for | After a reset, for all games |
| Texture compression | ASTC textures on a card that cannot read them. Off: exact colours, four bytes a pixel. BC3 (default): at most one byte | After a reset, for all games |
| Graphics memory | Normal (default): leaves room for other programs. High: up to nearly all of the card's memory | After a reset, for all games |
| Don't wait for shaders | On (default): what needs a program that is still compiled can be missing for a few pictures. Off: the game waits | After a reset, for all games |

## Data folder

`$XDG_DATA_HOME/nx2emu` or `~/.local/share/nx2emu`.

| Path | Contents |
|---|---|
| `settings.txt`, `controls.txt` | Settings and controls. Without the file, the defaults |
| `games/` | Settings that are kept for a game |
| `saves/<program>/` | Saved games, as [Saves](hw/saves.md) says |
| `screenshots/` | Screenshots |
| `programs/<program>/` | Programs that were compiled for the graphics card. Without it they are compiled again |

## Platforms

Linux on x86-64, with a graphics card and a driver for Vulkan 1.3. When the card or the driver lacks something, nx2emu does
not start, and names what is missing on each card.
