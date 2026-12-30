#!/bin/sh
# macOS only. Run from the project folder.
#
#   sh objc/build.sh [folder]     (default: out)
#
# Builds folder/Metal.framework, then the example programs linked against it. Apple's own
# framework in /System is not touched: a program uses this one only if it was built with
# `-F folder -framework Metal` and can find it at run time.
#
# UNIVERSAL=1 builds for both arm64 and x86-64 (Intel Macs). It needs both Rust targets:
#   rustup target add aarch64-apple-darwin x86_64-apple-darwin
# APPLE_CLASS_NAMES=1 builds for a system without Apple's Metal (see Metal.h).
set -e
names=""
if [ "${APPLE_CLASS_NAMES:-}" = 1 ]; then
  names=-DOPENMETAL_APPLE_CLASS_NAMES
fi
out=${1:-out}
framework="$out/Metal.framework"

mkdir -p "$out"
archs=""
lib=target/release/libopenmetal.a
if [ "${UNIVERSAL:-}" = 1 ]; then
  archs="-arch arm64 -arch x86_64"
  cargo build --release --target aarch64-apple-darwin
  cargo build --release --target x86_64-apple-darwin
  lib="$out/libopenmetal.a"
  lipo -create target/aarch64-apple-darwin/release/libopenmetal.a \
    target/x86_64-apple-darwin/release/libopenmetal.a -output "$lib"
else
  cargo build --release
fi

rm -rf "$framework"
mkdir -p "$framework/Versions/A/Headers" "$framework/Versions/A/Resources"
header="$framework/Versions/A/Headers/Metal.h"
# programs that use the framework must see the same class names it was built with
{
  if [ -n "$names" ]; then echo "#define OPENMETAL_APPLE_CLASS_NAMES 1"; fi
  cat objc/include/Metal/Metal.h
} > "$header"
cp objc/include/Metal/OpenMetalLayer.h "$framework/Versions/A/Headers/"
cp objc/Info.plist "$framework/Versions/A/Resources/"
clang -dynamiclib -fobjc-arc -Wall $archs $names -Iobjc/include objc/OpenMetal.m "$lib" \
  -framework Foundation -liconv \
  -install_name @rpath/Metal.framework/Versions/A/Metal \
  -compatibility_version 1.0 -current_version 1.0 \
  -o "$framework/Versions/A/Metal"
ln -s A "$framework/Versions/Current"
for item in Metal Headers Resources; do
  ln -s "Versions/Current/$item" "$framework/$item"
done

for name in add_arrays compute_features render render_features render_state resources sync formats metal4_compute metal4_render metal4_pipelines drawables classic_more; do
  clang -fobjc-arc -Wall $archs -F "$out" "objc/examples/$name.m" \
    -framework Foundation -framework Metal -Wl,-rpath,@executable_path \
    -o "$out/${name}_openmetal"
done
