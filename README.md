# OpenMetal

An open-source, clean-room implementation of Apple's **Metal** API, written in Rust.

OpenMetal is not a wrapper around Vulkan and not a GPU driver. It is the Metal
programming model itself, written from scratch: devices, buffers, libraries,
pipelines, command queues and encoders, and the shader format that Metal uses.
Work is done by a *backend*. The backend that exists today runs Apple-compiled
shaders directly on the CPU, so the whole stack works and can be tested without
a GPU. GPU backends are a separate, later layer (see `docs/ROADMAP.md`).

No Apple code is used. See `docs/CLEAN-ROOM.md`.

## Status

This is early work. It is honest to say what is and is not there:

| Area | State |
| --- | --- |
| `.metallib` files (read and inspect) | works |
| AIR, Apple's LLVM based shader code (read and decode) | works |
| Metal-style API: device, buffer, library, function, compute pipeline, command queue, command buffer, compute encoder | works |
| Compute kernels (CPU backend), including loops, branches, structs, vectors, math functions (a real loop-and-branch shader from Apple's compiler is tested) | works |
| Single vertex or fragment function runs (CPU backend) | works |
| Render pipelines and draw calls (CPU backend) | triangle lists and strips, lines and line strips (all also instanced and indexed), perspective-correct, clipped at the near plane, with viewport, scissor, culling and winding, vertex descriptors, stencil, base vertex and instance, indirect draws, a depth test with a depth attachment, and blending with write masks per colour attachment (all factors and operations, the blend colour). Multisampling with resolve, depth bias and clamp, wireframe fill and occlusion queries. Points are squares of `[[point_size]]` |
| Textures (CPU backend) | 2D read, write and size queries from compute kernels; 8-bit (R, RG, RGBA, BGRA, sRGB), 16/32-bit float, Depth32Float and Stencil8 |
| Texture sampling (CPU backend) | 2D, 2D array, cube and depth-compare (`less_equal`) with `constexpr` samplers or sampler state objects: nearest and linear, clamp-to-edge and repeat, mip levels; fragment functions run in 2x2 quads |
| Render passes with several colour attachments and a depth attachment, clear or load, a depth output, `discard_fragment` (CPU backend) | works |
| Threadgroup memory and barriers (cooperative scheduling), all common atomics including compare-exchange, SIMD-group functions (sum, min, max, prefix sums, shuffles, vote, ballot) | works (CPU backend) |
| Events and shared events (command buffers wait for and signal them), fences on the blit, compute and render encoders, heaps of buffers and textures, textures on buffers, `didModifyRange:`, command buffer handlers, timing and debug groups, encoder status after errors, timestamp counters (CPU backend) | works |
| Blit command encoder: buffer copy and fill, texture copies (texture to texture, buffer to texture, texture to buffer, whole slices and levels), mipmap generation (CPU backend) | works for 2D textures and arrays |
| Threadgroups of a compute dispatch run on several CPU threads | works for large dispatches (8192 threads or more). Each worker runs its share on its own copy of the buffers and the changed bytes are merged in threadgroup order, so the result is the same as with one thread. Kernels that use device atomics stay on one thread. `OPENMETAL_THREADS=1` turns it off; `BufferSpace::threads` sets it in code |
| Compiling Metal Shading Language source | not yet (shaders are compiled by Apple's compiler first) |
| Real GPU backends | not planned in this repository |

Metal has 228 protocols and classes with 1,835 methods and properties. OpenMetal
implements 262 of them (14.3%). The exact list is in `docs/API-STATUS.md`.

GPU drivers are separate projects. To write one, see `docs/DRIVERS.md`.

## A first program

```rust
use openmetal::runtime::*;

fn main() -> Result<()> {
    let device = Device::system_default();
    let library = device.new_library_with_data(&std::fs::read("add.metallib").unwrap())?;
    let pipeline = device.new_compute_pipeline_state(&library.new_function("k_add").unwrap())?;

    let a = device.new_buffer(16, StorageMode::Shared)?;
    let b = device.new_buffer(16, StorageMode::Shared)?;
    let out = device.new_buffer(16, StorageMode::Shared)?;
    a.write(&[1.0f32, 2.0, 3.0, 4.0])?;
    b.write(&[10.0f32, 20.0, 30.0, 40.0])?;

    let queue = device.new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let mut encoder = command_buffer.new_compute_command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(Some(&a), 0, 0)?;
    encoder.set_buffer(Some(&b), 0, 1)?;
    encoder.set_buffer(Some(&out), 0, 2)?;
    encoder.dispatch_threads(Size::d1(4), Size::d1(4))?;
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();

    println!("{:?}", out.read::<f32>()?); // [11.0, 22.0, 33.0, 44.0]
    Ok(())
}
```

The names follow Metal (`newBufferWithLength:options:` is `Device::new_buffer`).
The same code is tested in `src/runtime.rs`.

Two runnable examples are in `examples/`:

```
cargo run --release --example add_arrays
cargo run --release --example triangle_vertices
```

## Build and test

You need Rust (stable, 1.75 or newer). Nothing else.

```
cargo build --release
cargo test --release
```

Some tests also run `spirv-val` when it is installed (package `spirv-tools`).
They skip that check when it is not.

## Tools

| Tool | What it does |
| --- | --- |
| `metallib-info file.metallib` | lists the shaders in a library, with hashes and versions; `--extract dir` saves each shader's LLVM bitcode |
| `air-dump file.bc` | shows the raw bitcode records; `--ir` shows decoded instructions and the shader interface |
| `air2spirv file.metallib -o dir` | optional: translates shaders to SPIR-V (see `docs/SPIRV-TOOL.md`) |

## Documentation

| File | Contents |
| --- | --- |
| `docs/ARCHITECTURE.md` | how the pieces fit together and why |
| `docs/API.md` | the Rust API, type by type, with the Metal name of every call |
| `docs/API-STATUS.md` | generated: every Metal protocol and how much of it exists here |
| `docs/AIR.md` | the `.metallib` and AIR formats, as observed in real files |
| `docs/CPU-BACKEND.md` | what the interpreter runs, and its limits |
| `docs/TESTING.md` | how tests work, where test shaders come from |
| `docs/ROADMAP.md` | what comes next, in order |
| `docs/CLEAN-ROOM.md` | what we may and may not use |
| `docs/SPIRV-TOOL.md` | the optional SPIR-V translator |

## Layout

```
src/bitstream.rs   LLVM bitstream reader
src/ir.rs          LLVM IR reader (types, constants, instructions, shader metadata)
src/metallib.rs    .metallib container reader
src/layout.rs      Metal memory layout rules
src/cpu.rs         CPU reference backend (AIR interpreter)
src/runtime.rs     the Metal-style API
src/spirv.rs       optional: SPIR-V writer
src/translate.rs   optional: AIR to SPIR-V
src/cfg.rs         optional: structured control flow for the SPIR-V translator
src/bin/           command line tools
tests/             tests and test shaders (tests/data)
samples/           Metal source files used to make real test shaders
tools/             scripts that make docs/API-STATUS.md
.github/workflows/ manual workflows (tests, real shader samples)
```

## GPU drivers

GPU drivers are separate projects. They implement `GpuDriver` (`src/driver.rs`); what a driver
cannot run is run on the CPU. So far this covers compute with buffers, from Rust programs.

## License

MIT, see `LICENSE`. This is an independent implementation, not affiliated with Apple. Metal is a
trademark of Apple Inc.
