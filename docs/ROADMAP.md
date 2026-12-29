# Roadmap

The goal is to understand how the CPU and the GPU work together, by building the Metal 4 API.
The GPU is simulated: a separate thread runs the shaders on the processor.
Steps are in order. No dates are promised.

## Done

- Read `.metallib` files and Apple's shader code (AIR), and run it on the CPU.
- Classic Metal API for compute, copying and drawing (see `API-STATUS.md`).
- Metal 4 compute path: command allocators and buffers, queue commit and events, argument tables,
  residency sets, dispatches, buffer copy and fill.
- Metal 4 render encoder, basic drawing: plain, instanced and indexed draws, viewport, scissor,
  culling, depth and stencil state.
- Metal 4 barriers and fences. Barriers change nothing here, because the GPU thread runs commands
  in order.
- A missing-barrier check for buffers in the Metal 4 compute encoder (`hazards()`, not in Metal).
- A separate "GPU" thread: `commit` returns at once, and the CPU waits with
  `wait_until_completed`, completion handlers or shared events.

## Next

1. **Missing-barrier check, the rest:** textures, render passes, more than one command buffer.
2. **Compute encoder, the rest:** texture copies, indirect dispatches.
3. **Render encoder, the rest:** indirect draws, base vertex and instance, blend colour, stencil
   reference, fill mode, depth bias and clip, occlusion queries.
4. **Pipelines:** `MTL4Compiler`, pipeline descriptors, counter heaps.
5. **Metal 4 in `Metal.h`** (Objective-C).

## Later

- Showing frames on screen (drawables).
- Mesh and tile pipelines, function linking, pipeline archives.
- Ray tracing, machine learning and tensors.
- Textures: integer colour targets, 1D and 3D, cube arrays, multisample reads in shaders,
  anisotropic filtering (some wait for compiled samples `31` to `34`).
- Per-sample shading (waits for sample `35`).
- Our own Metal Shading Language compiler (very large).

## To verify

- The Objective-C layer (`objc/`) needs macOS. Run the `Metal API` workflow to compare it with
  Apple's Metal.

## How we decide

A feature starts when a real sample for it exists (`samples/`), so the work is driven by what
Apple's compiler really produces, not by guesses.
