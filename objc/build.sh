#!/bin/sh
# macOS only. Builds the example against OpenMetal: run from the project folder.
set -e
cargo build --release
mkdir -p out
for name in add_arrays compute_features render render_features render_state; do
  clang -fobjc-arc -Wall -Iobjc/include objc/OpenMetal.m "objc/examples/$name.m" \
    target/release/libopenmetal.a -framework Foundation -liconv -o "out/${name}_openmetal"
done
