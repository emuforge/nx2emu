#!/bin/sh
# Makes expected.txt anew: Lichii's own formulas, run on made-up data. Usage: reference.sh LICHII, a checkout at the
# commit that ATTRIBUTION.md names. `stubs` stands in for its log and its memory; the formulas are Lichii's files.
set -eu
lichii=$(realpath "$1")/src
here=$(dirname "$(realpath "$0")")
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
renderer=$lichii/audio_core/renderer/command
g++ -std=c++23 -O1 -w -ffp-contract=off -I"$here/stubs" -I"$lichii" -o "$work/reference" "$here/main.cpp" \
    "$renderer"/resample/*.cpp "$renderer/data_source/decode.cpp" \
    "$renderer/mix/mix_ramp.cpp" "$renderer/mix/volume_ramp.cpp" "$renderer/mix/depop_for_mix_buffers.cpp" \
    "$renderer/effect/biquad_filter.cpp" "$renderer/effect/delay.cpp" "$renderer/effect/reverb.cpp" \
    "$renderer/effect/i3dl2_reverb.cpp" "$renderer/effect/light_limiter.cpp" "$renderer/effect/compressor.cpp"
"$work/reference" >"$here/expected.txt"
