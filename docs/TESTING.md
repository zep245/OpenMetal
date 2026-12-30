# Testing

Run everything with `cargo test --release`.

## Where test data comes from

Real shaders must come from Apple's compiler, so they are made on a macOS
runner and committed:

1. Write a Metal source file in `samples/`.
2. Run the **Metal samples** workflow (Actions tab, Run workflow). It compiles
   every file in `samples/` and uploads the `.metallib` files together with
   their readable code (`*.disasm.txt`).
3. Copy the `.metallib` files to `tests/data/samples/` and add tests.

The `*.disasm.txt` files are how we learn what the compiler really produced:
look there before guessing at a format.

Hand-written shaders in `tests/data/*.ll` are LLVM text in AIR style. They
reach cases the real samples do not (a loop with forward references, vec3
structs, a deliberately wrong layout). Make the bitcode with LLVM 14:

```
llvm-as-14 tests/data/k_loop.ll -o tests/data/k_loop.bc
```

The `.bc` files are committed, so building the project never needs LLVM.

## The sample shaders

| Sample | What it contains | Used by |
| --- | --- | --- |
| `01_triangle` | vertex id, array in a local variable, struct return, varying | all backends' tests |
| `02_stage_in` | vertex attributes (`[[stage_in]]`), flattened inputs | translator |
| `03_math` | many math functions, `air.convert` | CPU backend (against a Rust formula) |
| `04_branch` | a loop and an if/else (phi nodes) | CPU backend |
| `05_buffers` | `constant` struct with a matrix, `device` array, vertex attributes | CPU backend, translator |
| `06_texture` | `texture2d` sample with a sampler | error message only (not supported yet) |
| `07_compute` | the simplest kernel, two inputs and one output | everything |
| `08_buffer_layouts` | nested structs, `float3`, arrays | layout checks, CPU backend |
| `09_compute_builtins` | all compute built-ins, `uint3` | CPU backend, translator |
| `10_packed_and_instances` | `packed_float3`, instance id, flat varying, point size | CPU backend, translator |
| `11_compute_builtins_2d` | the same built-ins with `uint2` | CPU backend, translator |
| `12_threadgroup_reduce` | threadgroup memory (argument and static) and barriers | CPU backend, API |
| `13_atomics` | atomic add, min, max, exchange, compare-exchange | CPU backend |
| `14_simd` | `simd_sum` and the SIMD-group built-ins | CPU backend |
| `15_cas` | compare-exchange: a loop, and one with a non-zero expected value (this showed that the call returns the old value) | CPU backend |
| `16_more_atomics` | sub, and, or, xor, load, store, unsigned min and max | CPU backend |
| `17_threadgroup_atomics` | an atomic variable in threadgroup memory, reached through a constant address | CPU backend |
| `18_simd_more` | min, max, prefix sums, broadcast, shuffles, any, all | CPU backend |
| `19_simd_ballot` | `simd_ballot` | CPU backend |
| `20_texture_read_write` | texture read, write and size queries in a kernel | not yet used: to learn the real AIR for textures |
| `21_texture_sample_variants` | sampling with filter, address mode, level, bias, gradient, and a texture array | not yet used |
| `22_depth_and_cube` | depth comparison sampling and a cube map | not yet used |
| `23_render_outputs` | several render targets, depth output, discard, primitive id | not yet used |

## Test files

| File | What it checks |
| --- | --- |
| `src/layout.rs` (unit tests) | layout rules against Apple's reported sizes |
| `tests/metallib.rs` | the container, hashes, bitcode, interface strings; damaged files never panic |
| `tests/control_flow.rs` | branches and loops in the SPIR-V translator (small LLVM programs, checked with `spirv-val`) |
| `tests/events.rs` | events and a command buffer that waits for one (including from another thread), listeners, timing and handlers, debug groups, `didModifyRange:`, fences on the blit, compute and render encoders, heaps (placement, reuse, running out) |
| `tests/render.rs` | draw calls end to end: the sample triangle, scissor, viewport, culling and winding, the depth test and depth attachments, load and clear actions, several colour attachments with a depth output, instanced draws, checks of render pass descriptors, blending (every factor and operation, separate colour and alpha equations, the blend colour, write masks, per-attachment state), pipeline descriptors indexed draws (index order and type, offsets, primitive ids, an instanced quad, argument checks), lines (pixel rules, strips and lists, depth interpolation, clipping, scissor) and triangle strips (exact coverage, facing, primitive ids) |
| `tests/vertex_descriptor.rs` | vertex descriptors, checked independently of the code that wrote them: interpolated colours over a triangle and along a line, formats and the filler components, several buffers, offsets, per-instance and constant steps (also with a stride of 0), the errors when a pipeline is made, and reads past the end of a buffer |
| `tests/stencil_matrix.rs` | the stencil test operation by operation: all eight operations and their limits, read and write masks, every compare function, which operation runs for a stencil failure, a depth failure and a pass, front and back faces with their own state and reference, and the colour a failed test leaves alone |
| `tests/blit.rs` | the blit encoder: buffer and texture copies, fills, mipmap generation, argument checks |
| `tests/parallel.rs` | threadgroups on several threads: same results as one thread (including a non-uniform edge group, threadgroup memory and barriers), errors from a worker, device atomics staying correct |
| `tests/metal4_encoders.rs` | Metal 4: indirect dispatches and draws, base vertex and instance, texture copies, occlusion queries |
| `tests/metal4_compiler.rs` | Metal 4: the compiler, counter heaps, missing barriers on textures, render passes and across command buffers |
| `tests/present.rs` | drawables: presenting from the classic and Metal 4 queues, reuse |
| `tests/translate.rs` | entry point metadata; the optional SPIR-V translator; damaged bitcode |
| `tests/samples.rs` | every real sample: it translates and validates, or fails with the expected message |
| `tests/cpu.rs` | the interpreter on real shaders (vertex, fragment, math, loop and branch, buffers, compute) and on hand-written ones; damaged kernels never panic |
| `tests/runtime.rs` | the Metal-style API end to end, its error checks, shared buffers and offsets, `Send + Sync` |
| doc test in `src/runtime.rs` | the example in the API docs runs |

## How results are judged

- **Real shaders are checked against an independent calculation.** For example
  the math shader's result is compared with the same formula written in Rust,
  the triangle's vertex positions with the known coordinates, and the loop
  shader with a Rust loop.
- **Layouts are checked against Apple.** Buffers carry the size and alignment
  Apple's compiler computed; tests and the runtime compare them with ours.
- **Damaged input.** Several tests truncate files and change bytes at many
  positions. The code may return errors, but must never panic.
- **SPIR-V output** is validated with `spirv-val` when the tool is installed.

## Workflows (all manual)

| Workflow | Purpose |
| --- | --- |
| `OpenMetal build` | runs the tests and builds the docs on Linux, checks that the generated API page is current, and uploads the tools and example output |
| `Metal samples` | compiles `samples/*.metal` on macOS and uploads the libraries and readable code |
| `Metal info` | collects the public Metal headers and compiler versions from macOS (input for `tools/extract_api_index.py`) |

## Checking the translator by running it

`spirv-val` only proves that translated SPIR-V is valid. `tools/vulkan-check`
proves that it is right: it runs every buffer-only kernel on the CPU backend and
as SPIR-V on a Vulkan device (a software one is enough) and compares all output
buffers. See `tools/vulkan-check/README.md`, or start the **Vulkan check**
workflow.

## Damaged-input testing

Readers and translators must return errors for broken files, never crash. Apart
from the byte-flipping tests in `tests/`, a larger check was run by hand:
changing every byte of every sample shader in several ways (about 415,000
damaged shaders through the translator, and about 130,000 through the
interpreter) and looking for panics and hangs. It found two real faults, both
now fixed and covered by regression tests: a phi node naming a block that does
not exist, and a constant that contains itself (infinite recursion, which
aborts the process).

## Regenerating the API coverage page

```
python3 tools/extract_api_index.py <folder with Metal headers> docs/data/metal-api-index.txt
python3 tools/gen_api_status.py
```

Add a line to `docs/data/implemented.tsv` whenever a Metal member is
implemented. The generator fails if that line names something that is not in
the real Metal API, which catches typos in selector names.
