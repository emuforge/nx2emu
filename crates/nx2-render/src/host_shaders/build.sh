#!/usr/bin/env bash
# Makes the.spv files beside the sources, with glslangValidator and the flags (upstream reference)'s host_shaders/CMakeLists.txt.
# With --check it only compares them.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-}

build() {
  local source=$1 output=$2
  shift 2
  local made
  made=$(mktemp)
  glslangValidator -V --quiet -I. -DUseUniformBlock=1 "$@" -o "$made" "$source" --target-env spirv1.3
  if [[ $mode == --check ]]; then
    cmp "$made" "$output" || { rm "$made"; exit 1; }
    rm "$made"
  else
    mv "$made" "$output"
    chmod 644 "$output"
  fi
}

for source in *.vert *.frag *.comp; do
  build "$source" "$source.spv"
done

# Integer variants of the MSAA conversion shaders. They only differ from the float source in the sampler and output types,
# so they are generated from it via defines.
build convert_msaa_to_non_msaa.frag convert_msaa_to_non_msaa_sint.frag.spv -DSAMPLER_TYPE=isampler2DMS -DTEXEL_TYPE=ivec4
build convert_msaa_to_non_msaa.frag convert_msaa_to_non_msaa_uint.frag.spv -DSAMPLER_TYPE=usampler2DMS -DTEXEL_TYPE=uvec4
build convert_non_msaa_to_msaa.frag convert_non_msaa_to_msaa_sint.frag.spv -DSAMPLER_TYPE=isampler2D -DTEXEL_TYPE=ivec4
build convert_non_msaa_to_msaa.frag convert_non_msaa_to_msaa_uint.frag.spv -DSAMPLER_TYPE=usampler2D -DTEXEL_TYPE=uvec4
