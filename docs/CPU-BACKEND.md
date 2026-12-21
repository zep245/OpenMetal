# CPU reference backend

`src/cpu.rs` runs AIR directly. It is an interpreter over the instructions that
`ir.rs` decodes. It exists so that OpenMetal does real work with no GPU, and so
that every shader we can read can also be run and checked.

## What it does

- **Compute dispatch**: `dispatch_compute` runs the kernel once per thread. It
  supports `dispatchThreadgroups` and `dispatchThreads`, including
  non-uniform edge threadgroups (the last groups are smaller, and
  `threads_per_threadgroup` reports the real size of the group).
- **Single function runs**: `run_function` runs one vertex or fragment function
  for one invocation and returns its result (for example the position and
  colour of one vertex). This is how the shaders of the sample set are tested.
- **Argument binding**: `bind_args` builds the function's arguments from the
  entry point metadata, using a `ThreadCtx` that holds thread ids, vertex ids,
  vertex attributes, fragment inputs and buffer offsets.

## Threads, barriers and SIMD-groups

A thread is a resumable state (`ThreadState`): its values, its local memory,
and where it is (block and instruction). `Exec::advance` runs a thread until it
returns or reaches something that needs other threads, then reports why
(`Event::Done`, `Event::Barrier`, `Event::Simd`).

`dispatch_compute` makes a fresh set of threads for every threadgroup and
schedules them in one OS thread:

1. Run every ready thread until it finishes or has to wait.
2. **Barrier**: when every thread that is still running is waiting at a barrier,
   all of them continue. A thread that has already finished does not block the barrier.
3. **SIMD functions**: threads are grouped into SIMD-groups of 32 by their index in the
   threadgroup. When every running lane of a group has reached the same function
   (`air.simd_sum`), the result is computed over those lanes and given to all of them.
4. If nothing can continue (for example some threads wait at a barrier and others
   at a SIMD function), the dispatch fails with "threads wait at different barriers
   or SIMD functions".

All barriers are treated alike: the scheduler does not check that threads wait at
the *same* barrier in the source, only that all running threads are waiting.

Threadgroup memory lives in regions that exist for one threadgroup at a time:
the kernel's static `threadgroup` variables first, then one region per
`[[threadgroup(n)]]` argument, sized from `BufferSpace::group.arg_sizes`. Total
threadgroup memory is limited to 32 KiB.

## Values and memory

A value is a `Val`: an integer (with its bit width), half, float or double
(`f32` or `f64` in Rust), a vector, an aggregate (struct or array), or a pointer.
A pointer is a space (`Local` or `Buffer`), an id, and a byte offset.

Memory is bytes. Loads and stores convert between values and bytes with the
layout rules in `layout.rs`, so struct and vector layouts are the same ones a
GPU would see (a `float3` takes 16 bytes). A store of a three element vector
writes 12 bytes and leaves the padding alone.

Every access is bounds checked. A read or write outside a buffer is an
`ExecError`, which the runtime reports through the command buffer. (Metal
leaves this undefined.)

## Instructions

| Group | Supported |
| --- | --- |
| Integer arithmetic | add, sub, mul, udiv, sdiv, urem, srem, shl, lshr, ashr, and, or, xor on any width up to 64, scalar or vector. Division by zero is an error. Shifts by at least the width give 0. |
| Float arithmetic | fadd, fsub, fmul, fdiv, frem, fneg on half, float, double, scalar or vector. Float math is done in `f32` so rounding matches a GPU. |
| Comparison and select | all integer and float predicates (ordered and unordered), scalar or vector; `select` with a scalar or vector condition |
| Casts | trunc, zext, sext, fptoui, fptosi, uitofp, sitofp, fptrunc, fpext, bitcast (including between vector and scalar types, through bytes), pointer bitcast |
| Memory | alloca, load, store, getelementptr (struct, array and vector indexing) |
| Vectors and aggregates | extractelement, insertelement, shufflevector, extractvalue, insertvalue |
| Control flow | br, conditional br, phi, ret. `unreachable` is an error. |
| Calls | see below |

## Functions

Names are matched after removing the `llvm.`, `air.` and `fast_` prefixes and
the type suffix, so `air.fast_sqrt.v4f32` and `llvm.sqrt.f32` are both `sqrt`.
Vector arguments are handled lane by lane.

| Group | Functions |
| --- | --- |
| Rounding and sign | `floor ceil trunc round rint roundeven fract fabs sign saturate` |
| Powers and logs | `sqrt rsqrt pow exp exp2 log log2 log10` |
| Trigonometry | `sin cos tan asin acos atan atan2 sinh cosh tanh` |
| Selection and blending | `fmin fmax minnum maxnum min max clamp mix step smoothstep fma fmuladd fmod` |
| Vector geometry | `dot length distance normalize cross` |
| Integer | `smin smax umin umax abs` |
| Conversion | `air.convert.*` (float, signed, unsigned, and from `i1`) |
| Memory | `llvm.memcpy`, `llvm.memmove`, `llvm.memset` |
| Synchronisation | `air.wg.barrier` (compute dispatches only) |
| Atomics | `air.atomic.<global\|local>.<op>` for `add`, `sub`, `and`, `or`, `xor`, `min`, `max` (signed and unsigned), `xchg`, `load`, `store` and `cmpxchg.weak`, on 32 and 64 bits, in buffers and threadgroup memory. `cmpxchg` returns the old value and stores it into `expected` when the exchange fails |
| SIMD-group | `air.simd_` `sum`, `min`, `max`, `prefix_inclusive_sum`, `prefix_exclusive_sum`, `broadcast_first`, `shuffle`, `shuffle_down`, `shuffle_up`, `all`, `any`, `ballot`, on scalar values (`min` and `max` only on floats). A lane that shuffles from a lane that does not exist gets its own value |
| Constants | constant address expressions (`getelementptr` on a variable) |
| Ignored | `llvm.lifetime.*`, `llvm.assume`, `llvm.dbg.*` |

Anything else fails with `function '<name>' is not implemented in the CPU backend yet`.

## Precision

Metal's fast math functions (`air.fast_*`) have implementation-defined
precision, so different GPUs give slightly different results. The CPU backend
computes transcendental functions in `f64` and rounds to `f32`, which is more
accurate than a GPU. Tests that compare against plain Rust math use a relative
tolerance of `1e-4`.

## Limits

- **Only what real samples showed.** Operations are implemented from names
  seen in Apple's real output. Not seen yet, so not implemented: the strong
  compare-exchange, integer `simd_min`/`simd_max`, other SIMD forms (such as
  `simd_xor` or quad-group functions), and float atomics. They fail with a clear message.
- **Single OS thread.** Threads of a group are interleaved only at barriers and
  SIMD functions, so data races are not modelled.
- **No textures or samplers.**
- **No rendering.** There is no rasterizer, so draw calls do not exist. Single
  vertex and fragment functions can be run on their own.
- **Speed.** One thread, an interpreter, and values are cloned freely. Fine for
  tests and small dispatches, slow for large ones.
- **Step limit.** A thread that runs more than 50 million instructions stops
  with "the shader ran too long (endless loop?)".

## Why an interpreter and not a translation

The same AIR could be translated to another language (OpenMetal has an optional
SPIR-V translator, see `SPIRV-TOOL.md`). The interpreter keeps Metal's own
behaviour: arbitrary control flow, Metal's memory layout, bounds checks, and the
exact meaning of its built-in values. It also supports shaders the translator
refuses, such as the real loop and branch sample.
