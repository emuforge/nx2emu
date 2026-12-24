# Game files

nx2emu opens a game from one file, and reads it where it is: nothing is unpacked. The code is
`crates/nx2-formats`. `nx2emu-dev mount FILE` says what is in a file.

## `.nx`

The container of [nxformat](https://github.com/fab918/nxformat), versions 0.2 and 0.3. The reader follows
nxformat's own, by fab918 (MIT), as it is in Lichii.

| Part | What it has | What protects it |
|---|---|---|
| two headers, 4 KiB each | where all other parts are | CRC-32C |
| data | blocks of up to 1 MiB, raw or one Zstandard frame each | a CRC-32C for each 16 KiB |
| media | control data and icons | SHA-256 each |
| catalog | games, programs and versions | SHA-256 |
| manifest | folders, files, and the blocks of each file | SHA-256 |
| block table and checksums | where each block is | SHA-256 |

- The newer header that is whole counts. When what it leads to is damaged, the older one is used, so a file
  survives an edit that was cut short.
- A version is a complete set of files. An update does not need the base to be read, and shares its blocks.
  The newest version is the one that starts.
- All tables are checked when a file is opened, with a number for each version that covers all of its paths,
  sizes and hashes. Data is checked each time that it is read.
- Limits: 500,000 files, 250,000 folders, 4,000,000 blocks, a manifest of 128 MiB, folders 256 deep. They are
  nxformat's.
- 64 MiB of decoded blocks are kept in memory. Raw blocks are left to the host's file cache.

**Not supported, and refused with a message:** games for the first Switch, and `.nx` files that hold package files
(`.nca`) and no plain folders.

## `.nup`

A header (0x80 bytes, `NUP\x01`), a table of contents with a SHA-256, and the files' bytes at multiples of 16. The table has
packages (0x40 bytes each), folders (0x18), files (0x50), a list of what is in each folder, and names. The layout and the
rules below are Lichii's. **No real `.nup` file was read yet:** all tests use files that they make.

- **Packages** are games, updates and add-ons, each with a folder `exefs`, a folder `romfs` or both. The newest update is
  started. Its files lie over those of the game, so a file that an update takes away is still there.
- **A game for the first Switch** can hold its Switch 2 program in a second package, or in an update in `program1`,
  `program/1` or `program/program1`. That one is started. An add-on with `System/AoCUpgradeVersion.txt` or a file with
  `.Nin_Ounce` in its name is part of the data then.
- **Files** are stored as they are, or as Zstandard frames over their whole length. Those can only be read from their
  start, so 256 MiB of decoded parts and up to eight decoders are kept. A jump back in a large packed file decodes it again
  from its start. A window over 128 MiB is refused.
- **Checks:** the table when the file is opened. A file's SHA-256 covers all of it and is only checked by `verify`. A packed file
  with too many or too few bytes is an error when it is read.
- **Names, icons and control data** are numbered fields. Some files were written with all numbers one too low; which it is
  is guessed from what is in the fields.
- **Limits** are ours but for the depth: folders 128 deep, a table of 256 MiB, 64 MiB of names and icons for a package,
  1,000,000 files and folders in one tree.

**Not done:** Lichii gives the game another texture when a `.zs` file in a bad dump has no header. Ours gives what is in the
file. Add-ons that are not such an upgrade are not offered to the game.

## `main.npdm`

What a program may do and how its process is made: address space, first thread, rights, and services. The signed
part (`ACID`) starts with a signature and a key that have 0x300 bytes on the Switch 2, and 0x200 on the first Switch.
Which of the two it is shows by where `ACID` is. The layout is from Lichii.

## NSO

`rtld`, `main`, `subsdk0` to `subsdk9` and `sdk`, placed in memory in this order. Each has three segments (code,
constants, variables), which can be packed with LZ4 and can have a SHA-256. A module is refused when its segments are
not on pages of their own and in order, as the console's loader does by Lichii's notes. Relocation is the
game's own work, in `rtld`.

**Missing:** [ZBIC](zbic.md), a second way to pack segments that newer games use (bit 7 of the flags). A module that has it is
refused with a message.
