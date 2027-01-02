#!/bin/sh
# macOS only, after objc/build.sh has run and the example programs have written out/*.openmetal.txt.
# Puts the framework, the test programs and what they should print into one folder, to copy to a
# system that has no Metal of its own, and run with: sh run.sh
set -e
# the oldest macOS version the binaries say they run on
export MACOSX_DEPLOYMENT_TARGET=13.0
dir=out/standalone
rm -rf "$dir"
NO_WINDOW=1 APPLE_CLASS_NAMES=1 sh objc/build.sh "$dir"
clang -fobjc-arc -Wall -arch x86_64 -F "$dir" objc/examples/frame_handler.m \
  -framework Foundation -framework Metal -Wl,-rpath,@executable_path -o "$dir/frame_handler_openmetal"

mkdir -p "$dir/tests/data/samples" "$dir/expected"
cp tests/data/samples/*.metallib "$dir/tests/data/samples/"
# render_state loads one shader that is compiled during the run, not kept in the project
mkdir -p "$dir/out"
cp out/30_fragment_bytes.metallib "$dir/out/"
names=""
for program in "$dir"/*_openmetal; do
  name=$(basename "$program" _openmetal)
  cp "out/$name.openmetal.txt" "$dir/expected/$name.txt"
  names="$names $name"
done

# every library that has to exist on the target system
otool -L "$dir/Metal.framework/Versions/A/Metal" "$dir"/*_openmetal |
  grep -v ':$' | awk '{print $1}' | grep -v '^@rpath' | sort -u > "$dir/libraries.txt"

cat > "$dir/run.sh" <<RUN
#!/bin/sh
cd "\$(dirname "\$0")"
failed=""
for name in$names; do
  # a program that fails, or a missing file, must not pass because both sides are empty
  if out=\$(./\${name}_openmetal 2>\$name.log) && [ -s expected/\$name.txt ] && [ "\$out" = "\$(cat expected/\$name.txt)" ]; then
    echo "ok   \$name"
  else
    echo "FAIL \$name"
    cat \$name.log
    failed="\$failed \$name"
  fi
done
echo "failed:\$failed"
[ -z "\$failed" ]
RUN
