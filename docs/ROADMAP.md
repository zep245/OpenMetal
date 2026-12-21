# Roadmap

Ordered by what unlocks the most. Nothing here is promised for a date.

## Done

- Read `.metallib` files and LLVM bitcode (AIR) with no LLVM dependency.
- Decode types, constants, instructions and shader metadata.
- Metal memory layout, checked against Apple's own numbers.
- CPU reference backend: compute kernels, single vertex and fragment functions.
- Metal-style API for the compute path (38 Metal members).
- Threadgroup memory (argument and static) and barriers, with a cooperative
  scheduler; `add`, `min`, `max`, `xchg` atomics; `simd_sum`.
- Optional AIR to SPIR-V translator.

## Next: make the compute path complete

1. **The rest of atomics and SIMD-group functions.** Compare-exchange, `sub`, `and`,
   `or`, `xor`, load, store, atomics in threadgroup memory; `simd_min/max`,
   prefix sums, broadcast, shuffles, votes. Each one waits for a real sample
   (`samples/15` to `19`) so the names and the meaning of results are confirmed
   first.
2. **More of `MTLDevice` and `MTLBuffer`**: heaps, `didModifyRange:`, buffer
   views, events and fences, `MTLCommandBuffer` timing and error details.
3. **Blit command encoder**: copy, fill and synchronise buffers.
4. **Faster execution**: run threadgroups on several CPU threads.

## Then: graphics

6. **Textures and samplers**: `MTLTexture`, descriptors, pixel formats, the
   `air.sample_texture_*` and `air.read_texture_*` functions, filtering.
7. **Render pipelines and a software rasterizer**: vertex fetch, primitive
   assembly, clipping, interpolation, depth and stencil, blending, render
   passes. Draw calls then run end to end and produce images.
8. **Render command encoder** and the rest of the render API.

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
