# Roadmap

The goal is to understand how the CPU and the GPU work together, by building the Metal 4 API.
Today the GPU is simulated: a separate thread runs the shaders on the processor. A backend for
real GPUs is planned, and x86-64 is the main target.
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
- A missing-barrier check for the Metal 4 encoders (`hazards()`, not in Metal).
- The rest of the Metal 4 compute and render encoder calls listed in `API-STATUS.md`.
- `MTL4Compiler`, its pipeline descriptors and timestamp counter heaps.
- A separate "GPU" thread: `commit` returns at once, and the CPU waits with
  `wait_until_completed`, completion handlers or shared events.
- Drawables without a window: a layer, and presenting frames from both queues.
- `CAMetalLayer` without a window in the Objective-C layer (`Metal/OpenMetalLayer.h`).

## Next

1. **x86-64 `Metal.framework`:** one framework for Intel and Apple Silicon Macs
   (`UNIVERSAL=1 sh objc/build.sh`).
2. **GPU backend with Vulkan**, first on x86-64 Linux with an Intel GPU. The CPU backend stays, as
   the default and as the reference that GPU results are compared with. It builds on the
   AIR to SPIR-V translator (`SPIRV-TOOL.md`), which does not cover every shader feature. In order:
   - Open a Vulkan device and choose it at run time; fall back to the CPU if there is none.
   - Compute: buffers and dispatches, until `add_arrays` runs on the GPU.
   - Command buffers, barriers, fences and events on Vulkan's own.
   - All the compute samples, with the same results as the CPU.
   - Textures, samplers and render pipelines, until the render samples match.
   - Windows, then showing frames in a window.

## Later

- Showing frames in a window (`CAMetalLayer` works off screen only).
- Mesh and tile pipelines, function linking, pipeline archives.
- Ray tracing, machine learning and tensors.
- Textures: integer colour targets, 1D and 3D, cube arrays, multisample reads in shaders,
  anisotropic filtering (some wait for compiled samples `31` to `34`).
- Per-sample shading (waits for sample `35`).
- Our own Metal Shading Language compiler (very large).

## To verify

- The x86-64 build of `Metal.framework` has not been built or run.
- Counter heaps and timestamps in the Objective-C layer are not exercised by any example.
- The Objective-C layer (`objc/`) needs macOS. Run the `Metal API` workflow to compare it with
  Apple's Metal.

## How we decide

A feature starts when a real sample for it exists (`samples/`), so the work is driven by what
Apple's compiler really produces, not by guesses.
