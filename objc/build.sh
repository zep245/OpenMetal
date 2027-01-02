#!/bin/sh
# macOS only. Run from the project folder.
#
#   sh objc/build.sh [folder]     (default: out)
#
# Builds folder/Metal.framework, then the example programs linked against it. Apple's own
# framework in /System is not touched: a program uses this one only if it was built with
# `-F folder -framework Metal` and can find it at run time.
#
# Everything is built for x86-64 only. On an Apple Silicon Mac the programs run under Rosetta.
#   rustup target add x86_64-apple-darwin
# NO_WINDOW=1 leaves out QuartzCore and CoreGraphics, and the window demo, for a system that does not
# have them yet.
# APPLE_CLASS_NAMES=1 builds for a system without Apple's Metal (see Metal.h).
set -e
names=""
if [ "${APPLE_CLASS_NAMES:-}" = 1 ]; then
  names=-DOPENMETAL_APPLE_CLASS_NAMES
fi
out=${1:-out}
framework="$out/Metal.framework"

mkdir -p "$out"
archs="-arch x86_64"
cargo build --release --target x86_64-apple-darwin
lib=target/x86_64-apple-darwin/release/libopenmetal.a

rm -rf "$framework"
mkdir -p "$framework/Versions/A/Headers" "$framework/Versions/A/Resources"
header="$framework/Versions/A/Headers/Metal.h"
# programs that use the framework must see the same class names it was built with
{
  if [ -n "$names" ]; then echo "#define OPENMETAL_APPLE_CLASS_NAMES 1"; fi
  cat objc/include/Metal/Metal.h
} > "$header"
# without QuartzCore, programs that include the header must see that too
{
  if [ "${NO_WINDOW:-}" = 1 ]; then echo "#define OPENMETAL_NO_QUARTZCORE 1"; fi
  cat objc/include/Metal/OpenMetalLayer.h
} > "$framework/Versions/A/Headers/OpenMetalLayer.h"
cp objc/Info.plist "$framework/Versions/A/Resources/"
screen="-framework QuartzCore -framework CoreGraphics"
if [ "${NO_WINDOW:-}" = 1 ]; then
  screen=""
  names="$names -DOPENMETAL_NO_QUARTZCORE"
fi
clang -dynamiclib -fobjc-arc -Wall $archs $names -Iobjc/include objc/OpenMetal.m "$lib" \
  -framework Foundation $screen -liconv \
  -install_name @rpath/Metal.framework/Versions/A/Metal \
  -compatibility_version 1.0 -current_version 1.0 \
  -o "$framework/Versions/A/Metal"
ln -s A "$framework/Versions/Current"
for item in Metal Headers Resources; do
  ln -s "Versions/Current/$item" "$framework/$item"
done

for name in add_arrays compute_features render render_features render_state resources sync formats metal4_compute metal4_render metal4_pipelines drawables classic_more indirect_commands common_calls; do
  clang -fobjc-arc -Wall $archs $names -F "$out" "objc/examples/$name.m" \
    -framework Foundation -framework Metal -Wl,-rpath,@executable_path \
    -o "$out/${name}_openmetal"
done

[ "${NO_WINDOW:-}" = 1 ] && exit 0

# The window demo. Its AppKit half is compiled against Apple's headers alone.
clang -fobjc-arc -Wall $archs -c objc/examples/window_app.m -o "$out/window_app.o"
clang -fobjc-arc -Wall $archs -F "$out" -c objc/examples/window_draw.m -o "$out/window_draw.o"
clang $archs -F "$out" "$out/window_app.o" "$out/window_draw.o" \
  -framework Foundation -framework Metal -framework AppKit -framework QuartzCore -framework CoreGraphics \
  -fobjc-arc -Wl,-rpath,@executable_path -o "$out/window"
