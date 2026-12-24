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

Recognised, and not supported yet.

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
