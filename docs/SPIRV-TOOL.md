# Optional tool: AIR to SPIR-V

`air2spirv` translates the shaders of a `.metallib` to SPIR-V for Vulkan. It was
the first thing built in this project and still works, but it is **not part of
the Metal implementation**: the runtime and the CPU backend do not use it. It is
useful to compare behaviour and to run Metal shaders on Vulkan hardware.

```
air2spirv file.metallib -o out_folder
```

It writes one `.spv` per shader, prints what the Vulkan pipeline must provide,
and every output passes `spirv-val`.

## What it supports

- Vertex, fragment and compute shaders **without branches or loops**.
- Inputs: vertex id, instance id, vertex attributes, fragment position, front
  facing, interpolated varyings (flat, no-perspective, centroid, sample).
- Outputs: position, point size, varyings, render targets.
- Buffers (`device` and `constant`), and compute built-ins.
- Arithmetic, comparisons, select, conversions (`air.convert.*`), vectors,
  structs, local arrays, and the common math functions.

Anything else stops with a clear message (control flow, textures, samplers,
threadgroup memory, barriers, atomics). The CPU backend supports control flow,
so for shaders with loops use the interpreter.

## Binding convention

- Every Metal buffer is a storage buffer in **descriptor set 0**; the binding
  number is the Metal buffer index.
- A buffer is seen as an array of its element type, so `device float *p` and
  `constant Uniforms &u` work the same way (element 0 is the struct).
- Buffers that Metal marks `const` are declared read-only.
- Memory layout follows `layout.rs` and is checked against the metadata.
- Compute: the threadgroup size is set with specialization constants 0, 1, 2.

## Things to remember when drawing

- Metal and Vulkan clip space differ in Y; use a negative-height viewport.
- Metal's `vertex_id` does not include the first vertex of a draw; Vulkan's
  `VertexIndex` does. The tool prints a note about this.
- Varying locations are numbered in the order they appear; match vertex outputs
  and fragment inputs by name when building a pipeline.
