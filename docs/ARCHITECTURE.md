# Architecture

## The goal

Metal is three things stacked on each other:

1. **The API**: `MTLDevice`, buffers, queues, encoders, pipelines.
2. **The shader language and format**: Metal Shading Language (MSL) is compiled
   to AIR (Apple Intermediate Representation, LLVM bitcode) inside `.metallib` files.
3. **The GPU driver**: turns AIR into machine code for one GPU and sends commands to it.

OpenMetal writes (1) and the reading side of (2) in the open, and adds a
**backend** layer where (3) would plug in. The only backend today is a CPU
reference backend.

```
 your program
      |
      v
 runtime.rs        Metal-style API: Device, Buffer, CommandQueue, encoders
      |  records commands; runs them at commit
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
4. `CommandBuffer::commit` runs the calls in order. For each call it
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

**Commands run synchronously inside `commit`.** This is simple and
deterministic. `wait_until_completed` therefore returns immediately. An
asynchronous backend can change that without changing the API.

## Threading

`Device`, `Buffer`, `Library`, `Function`, `ComputePipelineState` and
`CommandQueue` are cheap to clone (they hold an `Arc`) and are `Send + Sync`.
A buffer's memory sits behind a `Mutex`. A dispatch works on a private copy and
writes it back at the end, so two command buffers never see each other's
half-finished work. The interpreter itself is single-threaded.
