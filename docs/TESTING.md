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

## Test files

| File | What it checks |
| --- | --- |
| `src/layout.rs` (unit tests) | layout rules against Apple's reported sizes |
| `tests/metallib.rs` | the container, hashes, bitcode, interface strings; damaged files never panic |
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

## Regenerating the API coverage page

```
python3 tools/extract_api_index.py <folder with Metal headers> docs/data/metal-api-index.txt
python3 tools/gen_api_status.py
```

Add a line to `docs/data/implemented.tsv` whenever a Metal member is
implemented. The generator fails if that line names something that is not in
the real Metal API, which catches typos in selector names.
