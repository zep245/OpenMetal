#!/bin/sh
# macOS only. Builds the example against OpenMetal: run from the project folder.
set -e
cargo build --release
mkdir -p out
clang -fobjc-arc -Wall -Iobjc/include objc/OpenMetal.m objc/examples/add_arrays.m \
  target/release/libopenmetal.a -framework Foundation -liconv -o out/add_arrays_openmetal
