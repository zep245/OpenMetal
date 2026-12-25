# Roadmap

Ordered by what unlocks the most. Nothing here is promised for a date.

## Done

- Read `.metallib` files and LLVM bitcode (AIR) with no LLVM dependency.
- Decode types, constants, instructions and shader metadata.
- Metal memory layout, checked against Apple's own numbers.
- CPU reference backend: compute kernels, single vertex and fragment functions.
- Metal-style API for the compute path (38 Metal members).
- Threadgroup memory (argument and static) and barriers, with a cooperative
  scheduler; the common atomics including compare-exchange (global and
  threadgroup); SIMD-group functions (sum, min, max, prefix sums, broadcast,
  shuffles, all, any, ballot).
- Optional AIR to SPIR-V translator, with branches and loops.
- Blit command encoder: buffer copy and fill, and texture copies (2D textures and arrays).
- The render command encoder on top of the rasterizer: several colour attachments and a depth attachment,
  viewport, scissor, culling, winding, depth test and instanced draws.
- Blending and write masks per colour attachment (`RenderPipelineDescriptor`).
- Events and shared events, fences, mipmap generation, heaps of buffers, `didModifyRange:`, scheduled handlers, command buffer timing and
  debug groups.

## Next: make the compute path complete

1. **The remaining odd corners of atomics and SIMD-groups**: the strong
   compare-exchange, float atomics, integer SIMD min and max, quad-group
   functions. Each waits for a real sample.
2. **More of `MTLDevice` and `MTLBuffer`** (events, fences, heaps of buffers, `didModifyRange:`,
   timing and debug groups are done): textures in heaps, buffer views
   (`newTextureWithDescriptor:offset:bytesPerRow:`), `MTLCommandBuffer` error details and logs.
3. **Blit encoder, rest**: counters (copies, fills, fences and mipmap generation are done).
4. **Faster execution**: threadgroups already run on several CPU threads (see README); what is left is speed inside a threadgroup (the interpreter itself).

## Then: graphics

6. **Textures and samplers**: `MTLTexture`, descriptors, pixel formats, the
   `air.sample_texture_*` and `air.read_texture_*` functions, filtering.
7. **Render pipelines and a software rasterizer** (triangle lists, clipping,
   interpolation, depth test, blending and render passes are done): stencil,
   other primitive types (strips, lines, points), indexed draws, vertex
   descriptors, multisampling.
8. **Render command encoder, rest**: the pieces above, then indirect draws,
   `setVertex*` for textures and samplers, `setFragmentSamplerState`, and
   the rest of the render API.

## Then: independence from Apple's compiler

9. **Metal Shading Language compiler.** Compile MSL source to AIR ourselves
   (`newLibraryWithSource:`). MSL is C++14 based, so this is a front end for a
   C++ dialect plus the Metal standard library written from scratch. It is the
   largest single item.
10. **A C interface and C++ headers** so that programs written against Metal can
    be compiled against OpenMetal (similar in spirit to Apple's `metal-cpp`).

## Not in this repository

- GPU backends (drivers). The backend boundary exists so they can be written
  separately: an AIR to machine code compiler and command submission for one
  GPU is a project of its own.
- Metal 4 features (machine learning pipelines, argument tables). 57 of Metal's
  classes are Metal 4; they come after the classic API is in good shape.

## How we decide

A feature starts when a real sample for it exists (`samples/`), so the work is
driven by what Apple's compiler really produces, not by guesses.
