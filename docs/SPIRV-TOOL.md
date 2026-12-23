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

- Vertex, fragment and compute shaders, **including branches and loops**: `if`/`else`, nested ifs,
  `for`/`while`/`do` loops (also nested), `break`, `continue` and early `return`. See "Control flow" below.
- Inputs: vertex id, instance id, vertex attributes, fragment position, front
  facing, interpolated varyings (flat, no-perspective, centroid, sample).
- Outputs: position, point size, varyings, render targets.
- Buffers (`device` and `constant`), and compute built-ins.
- Textures and samplers: `texture2d`, `texture2d_array`, `texturecube` and `depth2d` (float), with
  `sample` (implicit level, explicit `level()`, `bias()`, `gradient2d()`, constant offsets),
  `sample_compare`, `read`, `write` and `get_width/height`. Sampled and read-only textures are
  sampled images in set 1 (binding = texture index); written textures are storage images, also set 1
  (they need the `shaderStorageImageWriteWithoutFormat` feature). Samplers are separate bindings in
  set 2: an argument uses its index; a `constexpr sampler` of the shader becomes binding 16 + n, and
  the tool prints the settings to create it with (Vulkan cannot keep them in the shader).
  Not translated: a minimum-LOD clamp, non-constant offsets, mip levels other than 0 for read/write,
  integer and half textures, 3D, multisampled and array writes, and sparse residency.
- SIMD-group functions as Vulkan subgroup operations (the module becomes SPIR-V 1.3, so Vulkan 1.1):
  `simd_sum`, `simd_min`, `simd_max`, the inclusive and exclusive prefix sums, `simd_broadcast_first`,
  `simd_shuffle`, `simd_shuffle_up`, `simd_shuffle_down`, `simd_all`, `simd_any` and `simd_ballot`, with
  `thread_index_in_simdgroup`, `threads_per_simdgroup`, `simdgroup_index_in_threadgroup` and
  `simdgroups_per_threadgroup`. The device needs the matching subgroup features (basic, vote,
  arithmetic, ballot, shuffle, shuffle relative). A Metal SIMD-group has 32 lanes; a Vulkan subgroup
  has the device's size (8 on llvmpipe, often 32 or 64 on GPUs), so a sum, a prefix sum or a ballot
  is only the same when the sizes are. A shuffle that reaches past the edge of the group is undefined
  in Metal, and the two sides differ there.
- Fragment outputs and inputs: several render targets, a depth output (`[[depth(any|greater|less)]]`,
  with the matching execution mode), `discard_fragment()` (OpKill, so the code after it in the same
  block must be only the branch), `front_facing`, and `primitive_id` (Vulkan only has PrimitiveId in a
  fragment shader when the device supports geometry shaders; the tool prints a note).
- Threadgroup memory (`threadgroup` variables and `[[threadgroup(n)]]` arguments), threadgroup
  barriers, and 32-bit atomics on threadgroup memory. A `[[threadgroup(n)]]` argument has no fixed
  size in Metal, so its length (in elements) is specialization constant 16 + n, default 1024.
- Atomics on 32-bit integers in `device` buffers: add, sub, min, max, and, or, xor, exchange,
  load, store and (weak) compare-exchange. Metal's memory order and scope are not translated:
  every atomic is relaxed at device scope (the tool prints a note).
- Arithmetic, comparisons, select, conversions (`air.convert.*`), vectors,
  structs, local arrays, and the common math functions.

Anything else stops with a clear message (64-bit atomics, dual-source blending, the texture cases listed above). The CPU backend supports all
of these, so for those shaders use the interpreter.

## Control flow

SPIR-V wants every `if` and loop declared up front, with its merge block (and,
for loops, its continue block). `src/cfg.rs` works these out from the LLVM
blocks. Where the shape does not fit it adds small empty blocks on edges (so
values and phi nodes stay valid, and phi nodes are rewritten when an edge
moves). It refuses, with a message:

- irreducible control flow (a jump into the middle of a loop);
- a loop that can be left in more than one place, such as a `return` inside a
  loop.

Every output is checked with `spirv-val` in `tests/control_flow.rs`. The
shaders are also *run*: `tools/vulkan-check` (see its README, and the manual
`Vulkan check` workflow) executes 27 kernels on a Vulkan device and on the CPU
backend and compares the results. That covers branches and loops, buffer and
threadgroup atomics, threadgroup memory and barriers, a texture read/write kernel, and SIMD-group functions (the CPU backend is run with the device's subgroup size).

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
