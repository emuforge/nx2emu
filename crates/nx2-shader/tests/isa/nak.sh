#!/usr/bin/env bash
# Compares our table with NAK, Mesa's shader compiler: builds NAK's own encoder with generate.rs and prints the lines.
#
#   nak.sh FOLDER [ROUNDS] [SEED] [EACH] > lines.txt
#
# EACH is how many lines to keep for each opcode. All of them, when it is not given.
# FOLDER is a scratch folder outside the repository. It needs git, cargo and the network. Nothing of Mesa (MIT) is
# kept here: only the types that its build generates are stood in for, and no encoding is in those.
set -euo pipefail
commit=f725b21c8d5c0e3498ff119969902a69f859c844
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
work=$(cd "$1" && pwd)
mesa=$work/mesa/src
nak=$mesa/nouveau/compiler/nak

if [ ! -d "$work/mesa" ]; then
    git init -q "$work/mesa"
    git -C "$work/mesa" remote add origin https://gitlab.freedesktop.org/mesa/mesa.git
    git -C "$work/mesa" sparse-checkout set src/nouveau/compiler/nak src/util/rust src/compiler/rust
    git -C "$work/mesa" fetch -q --depth 1 --filter=blob:none origin "$commit"
    git -C "$work/mesa" checkout -q FETCH_HEAD
fi

cd "$work"
mkdir -p {mesa_util,mesa_util_proc,compiler,compiler_proc,nak_ir_proc,nak_bindings,nak}/src
cat > Cargo.toml <<'END'
[workspace]
members = ["mesa_util", "mesa_util_proc", "compiler", "compiler_proc", "nak_ir_proc", "nak_bindings", "nak"]
resolver = "2"
END
package() {
    printf '[package]\nname = "%s"\nversion = "0.0.0"\nedition = "%s"\n%s\n' "$1" "$2" "$3" > "$1/Cargo.toml"
}
syn='[dependencies]
syn = { version = "2", features = ["full", "extra-traits"] }
quote = "1"
proc-macro2 = "1"'
package mesa_util 2021 ''
package mesa_util_proc 2021 "[lib]
proc-macro = true
$syn"
package compiler 2021 '[dependencies]
rustc-hash = "2"
mesa_util = { path = "../mesa_util" }'
package compiler_proc 2021 "$syn"
package nak_ir_proc 2021 "[lib]
proc-macro = true
$syn
compiler_proc = { path = \"../compiler_proc\" }"
package nak_bindings 2021 ''
package nak 2024 '[dependencies]
rustc-hash = "2"
mesa_util = { path = "../mesa_util" }
mesa_util_proc = { path = "../mesa_util_proc" }
compiler = { path = "../compiler" }
nak_ir_proc = { path = "../nak_ir_proc" }
nak_bindings = { path = "../nak_bindings" }'

modules() {
    local to=$1 from=$2
    shift 2
    : > "$to/src/lib.rs"
    for module in "$@"; do
        cp "$from/$module.rs" "$to/src/"
        echo "pub mod $module;" >> "$to/src/lib.rs"
    done
}
modules mesa_util "$mesa/util/rust" bitset bitview enum_as_u8
modules compiler "$mesa/compiler/rust" \
    as_slice cfg dataflow depth_first_search lower_bounded smallvec union_find vec_pair
cp "$mesa"/util/rust/proc/*.rs mesa_util_proc/src/
cp "$mesa"/compiler/rust/proc/*.rs compiler_proc/src/
cp "$nak/ir_proc.rs" nak_ir_proc/src/lib.rs
cat > nak_bindings/src/lib.rs <<'END'
#![allow(non_camel_case_types, non_upper_case_globals)]
pub const NAK_TS_DOMAIN_ISOLINE: u8 = 0;
pub const NAK_TS_DOMAIN_TRIANGLE: u8 = 1;
pub const NAK_TS_DOMAIN_QUAD: u8 = 2;
pub const NAK_TS_SPACING_INTEGER: u8 = 0;
pub const NAK_TS_SPACING_FRACT_ODD: u8 = 1;
pub const NAK_TS_SPACING_FRACT_EVEN: u8 = 2;
pub type nak_mesh_topology = u32;
#[derive(Debug)]
pub struct nak_xfb_info {
    pub x: u32,
}
END
for module in ir legalize builder liveness ssa_value const_tracker reg_tracker sm20 sm32 sm50 sm70 sm70_encode \
    sm30_instr_latencies sm75_instr_latencies sm80_instr_latencies; do
    cp "$nak/$module.rs" nak/src/
done
# The latencies of shader model 120 come from a table that Mesa's build generates.
sed -i 's/SM120Latency/SM80Latency/g; /sm120_instr_latencies/d' nak/src/sm70.rs
cat > nak/src/api.rs <<'END'
pub struct Debug;
pub static DEBUG: Debug = Debug;
pub trait GetDebugFlags {
    fn annotate(&self) -> bool {
        false
    }
}
impl GetDebugFlags for Debug {}
END
cat > nak/src/sph.rs <<'END'
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OutputTopology {
    PointList,
    LineStrip,
    TriangleStrip,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PixelImap {
    Unused,
    Constant,
    Perspective,
    ScreenLinear,
}
END
cp "$here/generate.rs" nak/src/main.rs
cargo build -q -j "${JOBS:-5}" 2> build.log || { grep -A9 '^error' build.log >&2; exit 1; }
exec target/debug/nak "${@:2}"
