# OpenMetal

A hobby project: our own, clean-room version of Metal. No Apple code is used.
Everything here was worked out from public headers and from real files.

## Step 1: read `.metallib` shader libraries

`metallib-info` opens a `.metallib` file and shows:

- the header, and every function (name, vertex/fragment/kernel, hash, versions)
- the LLVM code ("AIR") of each function, which it can save with `--extract`
- the interface names found in the shader (inputs, outputs, buffers)

```
cargo build --release
./target/release/metallib-info tests/data/triangle.metallib
./target/release/metallib-info tests/data/triangle.metallib --extract out
cargo test
```

`tests/data/triangle.metallib` was made on a GitHub macOS runner from
`triangle.metal` (see the `Metal info` workflow).

## Plan

1. Read `.metallib` files (done)
2. Turn AIR into SPIR-V so Vulkan can run the shaders
3. Skeleton of the Metal API, made from the public headers
4. Draw one triangle

## Notes on the format

The container layout is documented at the top of `src/metallib.rs`. Header
bytes 0x0A-0x0F are not understood yet and are printed raw.
