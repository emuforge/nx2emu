#!/usr/bin/env bash
# Makes the .spv files that are in the repository, with glslangValidator. With --check it only compares them.
set -euo pipefail
cd "$(dirname "$0")"
for source in *.vert *.frag *.comp; do
  if [[ ${1:-} == --check ]]; then
    made=$(mktemp)
    glslangValidator --quiet --target-env vulkan1.3 -g0 -o "$made" "$source"
    cmp "$made" "$source.spv" || { rm "$made"; exit 1; }
    rm "$made"
  else
    glslangValidator --quiet --target-env vulkan1.3 -g0 -o "$source.spv" "$source"
  fi
done
