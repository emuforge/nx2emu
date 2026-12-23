#!/usr/bin/env bash
# Writes TAR, with a folder `vectors` that has the source of the vectors example and all crates that it needs, so that it
# builds on another computer without network. Needs the network or the crates in cargo's own folder here.
set -euo pipefail
tar=$(realpath "${1:?the name of the tar to write}")
root=$(cd "$(dirname "$0")/../../../.." && pwd)
work=$(mktemp -d)
trap 'rm -r "${work:?}"' EXIT
mkdir -p "$work/vectors/crates" "$work/vectors/.cargo"
cd "$work/vectors"
cp "$root"/{Cargo.lock,COPYING} .
sed 's|, "apps/\*"||' "$root/Cargo.toml" > Cargo.toml
for name in types mem cpu jit; do cp -r "$root/crates/nx2-$name" crates/; done
sed -i '/^\[dev-dependencies\]/,/^$/d' crates/nx2-jit/Cargo.toml
cargo metadata --format-version 1 >/dev/null # Takes the crates of the other parts out of Cargo.lock.
cargo vendor > .cargo/config.toml 2>/dev/null
tar -C "$work" -czf "$tar" vectors
echo "$tar: $(ls vendor | wc -l) crates of others"
