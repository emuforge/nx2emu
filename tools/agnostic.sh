#!/usr/bin/env bash
# Refuses what would treat one game differently from another in crates/, and unsafe code outside of
# the exempted crates (`nx2-mem`, `nx2-jit`, `nx2-vk`, `nx2-render`, and `apps/nx2emu-libretro` for
# the dual libretro / forge-c C ABI export). A number that is no game's goes into tools/agnostic-allowed.txt, with what it is.
# A comparison of programs that decides nothing by which game it is, as between two packages of one file, says why at the
# end of its line: `// agnostic: WHY`. Never write one so that this script does not see it.
set -euo pipefail
cd "$(dirname "$0")/.."
bad=0
refuse() { # WHY, then lines on standard input
  local found
  found=$(cat)
  [[ -z $found ]] || { printf 'agnostic: %s\n%s\n' "$1" "$found" >&2; bad=1; }
}
allowed() { grep -vE '^ *(#|$)' tools/agnostic-allowed.txt | cut -d' ' -f1; }

# Each search runs in a process substitution, so that refuse() sets `bad` in this shell.
# Program IDs of games have 16 digits, start with 0100 or 0400, and end with 000, or 800 for an update.
refuse "a number that looks like a game's program ID" < <(
  grep -rnE --include='*.rs' '0x0_?[14]_?0_?0_?([0-9a-fA-F]_?){9}[08]_?0_?0\b|"0[14]00[0-9a-fA-F]{9}[08]00"' crates | grep -viFf <(allowed)
)
refuse 'a decision made by which game or shader it is' < <(
  grep -rnE --include='*.rs' '(program_id|title_id|build_id|shader_hash|program_hash) *(==|!=)|match *[a-z_.]*(program_id|title_id|build_id|shader_hash)' crates |
    grep -vE '// agnostic: .{20,}'
)
refuse 'no #![forbid(unsafe_code)]' < <(
  for crate in crates/* apps/*; do
    case $crate in crates/nx2-mem | crates/nx2-jit | crates/nx2-vk | crates/nx2-render | apps/nx2emu-libretro) continue ;; esac
    for root in "$crate"/src/lib.rs "$crate"/src/main.rs; do
      [[ ! -f $root ]] || grep -qE '^#!\[(forbid\(unsafe_code\)|cfg_attr\(not\(all\(target_os = "android", feature = "activity"\)\), forbid\(unsafe_code\)\))\]' "$root" || echo "$root"
    done
  done
)
exit "$bad"
