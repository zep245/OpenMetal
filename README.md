# OpenMetal

A hobby project: our own, clean-room version of Metal. No Apple code is used.
Everything here was worked out from public headers and from real files.

## What works now

**Step 1: read `.metallib` files** (`metallib-info`)
shows every shader in a library, and can save its LLVM code (AIR) with `--extract`.

**Step 2: turn shaders into SPIR-V** (`air2spirv`)
reads a `.metallib` (or a plain `.bc`) and writes one `.spv` file per shader.
The output is checked with `spirv-val` and works for Vulkan.

```
cargo build --release
./target/release/metallib-info tests/data/triangle.metallib
./target/release/air2spirv tests/data/triangle.metallib -o out
cargo test
```

`air-dump` is a debug tool: `air-dump file.bc` shows the raw bitcode records,
`air-dump --ir file.bc` shows the decoded instructions and shader interface.

## How it works

```
.metallib --metallib.rs--> LLVM bitcode (AIR) --bitstream.rs--> blocks/records
          --ir.rs--> types, constants, instructions, shader metadata
          --translate.rs + spirv.rs--> SPIR-V
```

No LLVM library is needed. We read the bitcode ourselves.

## What the translator supports (step 2)

- Vertex and fragment shaders with one block of code (no branches yet)
- Inputs: `vertex_id`, `instance_id`, fragment position, front facing,
  interpolated varyings (flat / no-perspective / centroid / sample)
- Outputs: position, point size, varyings, render targets
- Arithmetic, comparisons, select, conversions, vectors (extract, insert,
  shuffle), structs, local arrays, and the common math functions
  (sin, cos, sqrt, pow, mix, clamp, saturate, dot, normalize, ...)

Anything else stops with a clear message, for example
`control flow is not supported yet`.

## Not done yet (next steps)

1. Branches and loops (SPIR-V needs structured control flow)
2. Buffers (`device`, `constant`), textures and samplers
3. Compute kernels
4. Vertex attributes (`[[stage_in]]`): written but **untested**, because we have
   no real sample yet. Run the `Metal samples` workflow to get real ones.
5. The Metal API layer on top of Vulkan, then drawing a triangle

## Things to remember for later

- Metal and Vulkan clip space differ in Y: use a negative-height viewport
  (or flip Y in the vertex shader) when drawing.
- Metal's `vertex_id` does not include the first vertex of a draw; Vulkan's
  `VertexIndex` does. Fix when we write the draw code.
- Varying locations are numbered in the order they appear. When we build
  pipelines we must match vertex outputs and fragment inputs by name.

## GitHub workflows (all manual: Actions tab, then Run workflow)

| Workflow | What it does |
| --- | --- |
| `OpenMetal build` | tests, builds, runs both tools, validates the SPIR-V (Linux) |
| `Metal samples` | compiles `samples/*.metal` on a macOS runner and saves the `.metallib` files and their readable code |
| `Metal info` | collects the public Metal headers and the compiler version (macOS runner) |

## Files

- `src/bitstream.rs` LLVM bitstream reader
- `src/ir.rs` LLVM IR reader (types, constants, instructions, metadata)
- `src/metallib.rs` `.metallib` container reader
- `src/spirv.rs` SPIR-V writer
- `src/translate.rs` AIR to SPIR-V
- `tests/data/` real and hand-made test shaders
- `samples/` Metal shaders for the `Metal samples` workflow
