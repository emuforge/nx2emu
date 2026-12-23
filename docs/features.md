# Features

nx2emu has the
[base](https://github.com/emuforge/harness/blob/main/guides/commandments.md#the-base)
that every emuforge core has, and emulates the Nintendo Switch 2's hardware. **State** is
*done*, *planned*, *to be surveyed*, or *not for this console* with the reason.

## The base

| Feature | State |
|---|---|
| One binary with standard wrapping: standalone, `--core`, C API and libretro | planned |
| A game from its file on the command line, and the base's options | planned |
| The menu overlay, from forge: pause, savestates, controls, settings, reset and quit | planned |
| Window and fullscreen, aspect ratio, VSync, frame rate on screen, screenshots | planned |
| Sound and volume | planned |
| Gamepads on every port, plugged in at any time, and the keyboard | planned |
| Standard button mapping, with every control able to be mapped again | planned |
| The console's own saves | planned |
| Ten savestate slots for each game, with pictures, and starting from a state | planned |
| Settings kept between runs, and changed while a game runs | planned |
| Rewind and fast forward, from forge | *not for this console*: it is a live core with its own threads |
| What the base has for some consoles (3D picture options, widescreen, rumble, disc speed, CPU choice, host performance) | to be surveyed |

## The console's hardware

| Hardware | State |
|---|---|
| `.nx` and `.nup` files | planned |
| Each region | *not for this console*: games are not tied to one |
| Six ARM cores, the graphics processor with mesh shaders, sound, video decoding | planned |
| The Joy-Con 2, the Pro Controller, motion and rumble | planned |

## Extras

Everything else is an
[extra](https://github.com/emuforge/harness/blob/main/guides/commandments.md#extras):
an optional crate that plugs in. The plug points that nx2emu has are named here.
There are none yet. Playing back movies to test
the core is the lab's work.
