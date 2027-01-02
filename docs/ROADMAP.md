# Roadmap

The goal is to understand how the CPU and the GPU work together, by building the Metal 4 API.
Today the GPU is simulated: a separate thread runs the shaders on the processor. x86-64 is the main target.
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

Classic Metal (Metal 3 and older) comes first, because that is what x86 Mac programs use. Metal 4
stays, and more of it is added after.

1. **Run as many programs as possible:** the calls most programs make come first. Still
   missing: heap and counter extras, texture views, function constants and several viewports.
2. **x86-64 only:** no 32-bit and no ARM builds. Test on a real x86-64 Mac when there is one.
3. **Apps in windows:** `CAMetalLayer` shows frames; next are `MTKView` and screen refresh timing.
4. **The rest of classic Metal**, in the order real programs need it.

## Later

- Mesh and tile pipelines, function linking, pipeline archives.
- Ray tracing, machine learning and tensors.
- Textures: integer colour targets, 1D and 3D, cube arrays, multisample reads in shaders,
  anisotropic filtering (some wait for compiled samples `31` to `34`).
- Per-sample shading (waits for sample `35`).
- Our own Metal Shading Language compiler (very large).

## To verify

- The standalone test package (`objc/package-standalone.sh`) has not been built, or run on a
  system without Apple's Metal.
- The build without QuartzCore (`NO_WINDOW=1`) and `frameHandler` have not been compiled or run.
- Frames in a window (`objc/examples/window_app.m`) pass the check without a window; no window has
  been looked at.
- On the build runner Apple's side compared nothing for the three Metal 4 programs.
- The x86-64 build has not run on a real Intel Mac.
- Counter heaps and timestamps in the Objective-C layer are not exercised by any example.
- The Objective-C layer (`objc/`) needs macOS. Run the `Metal API` workflow to compare it with
  Apple's Metal.

## How we decide

A feature starts when a real sample for it exists (`samples/`), so the work is driven by what
Apple's compiler really produces, not by guesses.
