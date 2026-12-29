# Roadmap

Ordered by what unlocks the most. Nothing here is promised for a date.

## Main goal: Metal 4, and a driver interface anyone can build on

OpenMetal provides the API. GPU drivers are written by others, in their own projects, against
`src/driver.rs`, which asks only for what any GPU driver needs and nothing about particular hardware.
Metal 4 is built on the same core as the classic API, so a driver serves both.

1. ~~Metal 4 compute path: command allocators, command buffers, queue commit and events, compute
   encoder with dispatches, buffer copy and fill, argument tables, residency sets~~ (done in Rust).
2. ~~Driver interface for textures, samplers and drawing~~ (done, see `DRIVERS.md`). Still open:
   resources that stay on the GPU between calls, and loading a driver into `Metal.framework`.
3. Metal 4 render encoder, the rest of the compute encoder (textures, indirect), barriers and fences.
4. Metal 4 compiler and pipeline descriptors (`MTL4Compiler`), counter heaps.
5. Metal 4 in `Metal.h`.
6. Metal 4 machine learning and tensors.

The classic-API items below continue where Metal 4 or drivers need them.

## Done

- Read `.metallib` files and LLVM bitcode (AIR) with no LLVM dependency.
- Decode types, constants, instructions and shader metadata.
- Metal memory layout, checked against Apple's own numbers.
- CPU reference backend: compute kernels, single vertex and fragment functions.
- Metal-style API (262 of Metal's 1,835 members, see `API-STATUS.md`): devices, buffers, textures, libraries,
  compute and render pipelines, queues, command buffers and the compute, blit and render encoders.
- Textures and samplers on the CPU backend: 2D, 2D array, cube and depth textures in three pixel formats
  (RGBA8 unorm, RGBA32 float, depth32 float), `sample` (levels, bias, gradients, offsets, compare), `read`, `write`.
- Threadgroup memory (argument and static) and barriers, with a cooperative
  scheduler; the common atomics including compare-exchange (global and
  threadgroup); SIMD-group functions (sum, min, max, prefix sums, broadcast,
  shuffles, all, any, ballot).
- Optional AIR to SPIR-V translator: branches and loops, atomics, threadgroup memory and barriers,
  SIMD-group functions, textures and samplers, discard, depth output. Every shader in the samples translates;
  27 compute kernels are run on a Vulkan device and agree with the CPU backend (`tools/vulkan-check`).
- Blit command encoder: buffer copy and fill, and texture copies (2D textures and arrays).
- The render command encoder on top of the rasterizer: several colour attachments and a depth attachment,
  viewport, scissor, culling, winding, depth test, instanced draws and indexed draws (16- and 32-bit).
- Triangle strips, lines and line strips.
- Blending and write masks per colour attachment (`RenderPipelineDescriptor`).
- Textures in heaps, and textures on buffers (`newTextureWithDescriptor:offset:bytesPerRow:`), synced at command edges.
- Stencil (`Stencil8`, front and back state, all operations), vertex descriptors for `[[stage_in]]`, sampler
  state objects, `baseVertex` and `baseInstance`, indirect draws and dispatches, vertex-stage textures.
- 8-bit (including BGRA and sRGB) and 16/32-bit float pixel formats.
- Multisampling (2 and 4 samples) with colour resolve, depth bias, depth clamp, wireframe fill, primitive
  restart, occlusion queries; snorm, 16-bit unorm and RGB10A2 formats.
- Encoder execution status after a failed command buffer, and timestamp counter sample buffers.
- Events and shared events, fences, mipmap generation, heaps of buffers, `didModifyRange:`, scheduled handlers, command buffer timing and
  debug groups.
- Indirect command buffers encoded on the CPU (compute and draws; execute, copy and reset), stencil resolve,
  and all 8, 16 and 32-bit integer formats with one, two and four channels.

## Next: finish the compute path (nearly there)

1. **The remaining odd corners of atomics and SIMD-groups**: the strong
   compare-exchange (Metal Shading Language has no way to ask for it).
2. ~~`MTLDevice`, `MTLBuffer`, command buffer errors~~ (done; the CPU backend has no shader logs).
3. ~~Blit encoder counters~~ (done: timestamps).
4. **Faster execution**: threadgroups already run on several CPU threads (see README). Inside a threadgroup, fewer copies per thread and per call are done; `examples/bench.rs` and the `Benchmark` workflow measure it. Values are now mostly read without copying, loads and stores do not use the heap, and thread memory is reused between threadgroups.

## Then: graphics

5. **Textures and samplers, rest**: integer colour targets, 1D and 3D textures, cube arrays,
   reading multisampled textures in shaders, `gather` on arrays and cubes, anisotropic filtering.
   Waiting for compiled samples: `31` to `34`.
6. **Render pipelines and a software rasterizer, rest**: the combined depth-stencil formats,
   per-sample shading (waiting for `35`). Two rules are assumptions until a real GPU or
   sample says otherwise: which pixels a line lights (see `raster.rs`), and which vertex gives the flat inputs
   of a triangle-strip triangle (the lowest numbered one).
7. **Render command encoder, rest**: the rest of the render API. Indirect command buffers: not yet
   commands encoded by shaders, and not yet in `Metal.h`.

## Then: independence from Apple's compiler

8. **Metal Shading Language compiler.** Compile MSL source to AIR ourselves
   (`newLibraryWithSource:`). MSL is C++14 based, so this is a front end for a
   C++ dialect plus the Metal standard library written from scratch. It is the
   largest single item.
9. **A C interface and C++ headers** so that programs written against Metal can
    be compiled against OpenMetal (similar in spirit to Apple's `metal-cpp`).

## A pure Metal interface

`objc/` holds `Metal/Metal.h` and its classes in Objective-C, on top of the Rust core. It runs on
the CPU. The `Metal API` workflow builds the programs in `objc/examples` against OpenMetal and
against Apple's Metal and compares their output.

1. ~~Basic compute~~ (done).
2. ~~Textures, threadgroup memory, blit buffer copy and fill, loading libraries~~ (done).
3. ~~Basic drawing: render pipeline, one colour attachment, vertex and fragment buffers, textures,
   samplers, `drawPrimitives:`~~ (done).
4. ~~Rest of drawing: indexed, instanced and indirect draws, `setVertexBytes:` and
   `setFragmentBytes:`, depth and stencil tests, blending, vertex descriptors, several colour
   attachments, viewport, scissor, culling~~ (done).
5. ~~A real `Metal.framework` bundle that programs link to with `-framework Metal`, built by
   `objc/build.sh`~~ (done).
6. ~~Programs already built for Apple's Metal run on OpenMetal without being recompiled~~ (done for
   the example programs; only the library path inside each file is changed).
7. What the CPU core has and `Metal.h` did not: mipmaps, texture blits, multisampling with resolve,
   occlusion queries (written; done when the workflow passes). Also added, without a test yet: fill
   mode, depth clip and depth bias. Events, fences, heaps, cube and 2D array textures (written; done
   when the workflow passes). Combined depth-stencil textures and depth resolve (written, same
   condition). 1D and 3D textures wait for `samples/31_texture_1d_3d.metal` to be compiled.
8. A place for GPU drivers to plug in (`src/driver.rs`): compute with buffers (written; done when
   the tests pass). Later: textures, drawing, and loading a driver into `Metal.framework`.
   The drivers themselves are separate projects.

## Not in this repository

- GPU backends (drivers). The backend boundary exists so they can be written
  separately: an AIR to machine code compiler and command submission for one
  GPU is a project of its own.

## How we decide

A feature starts when a real sample for it exists (`samples/`), so the work is
driven by what Apple's compiler really produces, not by guesses.
