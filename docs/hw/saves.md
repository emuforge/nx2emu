# Saves

A game reads and writes its saves by paths, and asks for a commit when what it wrote belongs together. Until the
commit nothing of it counts. nx2emu keeps saves in a layout of its own, in `crates/nx2-services/src/saves.rs`.

| In the folder for saves | What it is |
|---|---|
| `<program>/` | All saves of one game, by its program number in 16 hexadecimal digits |
| `<program>/account-<user>/` | The save of one player |
| `<program>/device/` | The save that all players share |
| `<program>/cache-<index>/` | A cache storage |

Temporary storage is only in memory, and is gone when the machine ends.

## Inside of a save

- `index` is text. It has the sizes that the game gave the save, a line for each folder and each file with its path, and
  a last line with their number.
- `b1`, `b2` and so on have the data of the files, by the numbers in the index.

A path of the game is only a line in the index and never a path of the host, so it cannot lead out of the save. A link in
place of one of these files or folders is refused. The folder for saves itself can be a link.

## A commit

1. The data of each file that changed is written under a new number, and synced.
2. The new index is written as `index.new`, and synced.
3. `index.new` is renamed to `index`. The save is the new one from here on.
4. Data that the new index does not name is deleted.

When the program is killed before step 3, the save is the one before, and the next commit deletes what is left over.
A save that cannot be read is an error for the game. It is not changed, and no new one is made in its place.

An open save is in the host's memory. It can have up to 1 GiB, whatever sizes the game asks for, and nx2emu does not
refuse a write that goes over the game's own sizes.
