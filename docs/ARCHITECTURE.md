# Architecture

## The goal

Understand what runs on the CPU and what runs on the GPU.

| Source / API | Runs where? | Responsibility | In this project |
| --- | --- | --- | --- |
| `MetalRenderer.swift` | CPU | controls GPU work | your Rust program (`examples/`) |
| `MTLCreateSystemDefaultDevice()` | CPU-side API | obtains the device | `Device::system_default` |
| `MTLDevice` | CPU-side API | creates GPU resources | `Device` |
| `MTLBuffer` | shared or GPU memory | stores input and output data | `Buffer` |
| `MTLTexture` | GPU-accessible memory | stores image data | `Texture` |
| `MTLLibrary` | CPU-side API | provides compiled shader functions | `Library` |
| `MTLFunction` | CPU-side API | a shader entry point | `Function` |
| `MTLRenderPipelineState` | CPU-side API | configures the graphics pipeline | `RenderPipelineState` |
| `MTLComputePipelineState` | CPU-side API | configures the compute pipeline | `ComputePipelineState` |
| `MTLCommandQueue` | CPU-side API | queues GPU work | `CommandQueue`; Metal 4: `Mtl4CommandQueue` |
| `MTLCommandBuffer` | CPU-side API | holds encoded GPU commands | `CommandBuffer`; Metal 4: `Mtl4CommandBuffer` |
| `MTLComputeCommandEncoder` | CPU-side API | records compute commands | `ComputeCommandEncoder`; Metal 4: `Mtl4ComputeCommandEncoder` |
| `MTLRenderCommandEncoder` | CPU-side API | records rendering commands | `RenderCommandEncoder`; Metal 4: `Mtl4RenderCommandEncoder` |
| `MTLBlitCommandEncoder` | CPU-side API | records copy operations | `BlitCommandEncoder`; Metal 4 has none, copies go in the compute encoder |
| `Shaders.metal` | compiled for the GPU | shader source | `samples/*.metal`, compiled by Apple's compiler |
| kernel function | GPU | general computation | run by `cpu.rs` |
| vertex function | GPU | vertex processing | run by `cpu.rs` |
| fragment function | GPU | fragment processing | run by `cpu.rs`, from `raster.rs` |
| GPU execution units | GPU | execute shader instructions | simulated: a separate thread runs the shaders |
| command buffer completion | CPU notification | tells the CPU the GPU has finished | `wait_until_completed`, completed handler; Metal 4: commit feedback, shared event |
| `MTL4CommandAllocator` | CPU-side API | holds the memory commands are encoded into | `CommandAllocator` |
| `MTL4ArgumentTable` | set by CPU, read by GPU | tells shaders which buffers and textures to use | `ArgumentTable` |
| `MTLResidencySet` | CPU-side API | lists the resources the GPU must be able to reach | `ResidencySet` (recorded, not enforced) |
| `MTL4Compiler` | CPU | builds pipelines | not yet (see the roadmap) |

## How it fits together

```
 your program
      |
      v
 runtime.rs        Metal-style API: Device, Buffer, CommandQueue, encoders
      |  records commands; a GPU thread runs them after commit
      v
 backend           today: cpu.rs, an interpreter for AIR
      |
      v
 ir.rs             types, constants, instructions, shader metadata
      |
 bitstream.rs      LLVM bitstream (blocks and records)
      |
 metallib.rs       .metallib container: function table, bitcode section
      |
   .metallib file  (made by Apple's Metal compiler)
```

## Modules

| Module | Job |
| --- | --- |
| `metallib` | Reads the `.metallib` container: header, function table, one bitcode module per function. |
| `bitstream` | Reads the LLVM bitstream format into a tree of blocks and records. Knows nothing about meaning. |
| `ir` | Turns the tree into a typed IR: types, constants, functions with instructions, metadata. Also decodes the shader entry points (`air.vertex`, `air.fragment`, `air.kernel`). |
| `layout` | Size, alignment and member offsets of types in buffers. Checked against what Apple's compiler writes in the metadata. |
| `cpu` | Runs a function: one thread at a time. Dispatches compute grids. |
| `runtime` | The public Metal-style API. |
| `spirv`, `translate` | Optional AIR to SPIR-V translator. Not used by the runtime. |

## How a compute dispatch runs

1. `Device::new_library_with_data` parses the `.metallib` and keeps each function's bitcode.
2. `Device::new_compute_pipeline_state` decodes the function's IR (`ir::Module`)
   and finds its kernel entry point in the metadata. A function that is not a kernel is refused.
3. The encoder records `ComputeCall`s: the pipeline, a snapshot of the buffer
   bindings, and the dispatch size.
4. `CommandBuffer::commit` sends the calls to the device's GPU thread (`runtime/gpu_thread.rs`)
   and returns. That thread runs them in order. For each call it
   - makes a working copy of every bound buffer (one copy per buffer, even if bound at several indices),
   - calls `cpu::dispatch_compute`, which loops over threadgroups and threads,
     builds each thread's arguments from the entry point's metadata
     (`bind_args`), and runs the function,
   - copies the working copies back into the buffers.
5. The command buffer's status becomes `Completed`, or `Error` with the error.
   If a shader fails, the working copies are thrown away: the buffers keep the
   contents they had before that dispatch.

## Decisions and why

**Rust.** Memory safety matters when parsing untrusted binary files, and the
tests include damaged-file runs that must not crash. One static binary, no runtime.

**No LLVM library.** AIR is LLVM bitcode, but we read it ourselves
(`bitstream`, `ir`). This keeps the build to `cargo build` and avoids tying the
project to an LLVM version. LLVM 14's tools can read AIR, and we use them only
as a checking tool in tests and development.

**Apple's compiler is used to make shaders, not at run time.** Compiling MSL
source is a separate large job (see the roadmap). Until then, shaders are
compiled by Apple's compiler (the `Metal samples` workflow does this on a macOS
runner) and OpenMetal consumes the result.

**Backends are separate from the API.** `runtime` only records commands and
asks a backend to run them. This is what lets a faster backend (threads,
a JIT, a GPU) replace the interpreter later without changing the API.

**The interpreter reads AIR, not SPIR-V.** An early version of this project
translated AIR to SPIR-V. That translator still exists as an optional tool, but
the interpreter is the core: it keeps Metal's own semantics (control flow,
memory layout, address spaces) instead of squeezing them through another API.

**Errors, not crashes.** Everything that reads a file or runs a shader returns a
`Result`. Where Metal asserts on a mistake (for example a bad buffer index), the
Rust API returns `Error::InvalidArgument`. Where Metal reports a failure
through the command buffer, so do we (`status()` and `error()`).

**A separate "GPU" thread.** `commit` returns at once, as on real hardware, so the CPU has to
wait or be notified before it reads results. A command buffer waiting for an event is set aside and
does not block the thread. The Objective-C layer waits for the thread to go idle after each commit,
so programs built on `objc/` still see the work done when `commit` returns.

## Threading

`Device`, `Buffer`, `Library`, `Function`, `ComputePipelineState` and
`CommandQueue` are cheap to clone (they hold an `Arc`) and are `Send + Sync`.
A buffer's memory sits behind a `Mutex`. A dispatch works on a private copy and
writes it back at the end, so two command buffers never see each other's
half-finished work. Large dispatches are also split over several CPU threads.
