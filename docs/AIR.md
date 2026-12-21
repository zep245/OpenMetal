# The `.metallib` and AIR formats

Everything here was learned by reading real files made by Apple's Metal
compiler (the `Metal info` and `Metal samples` workflows make them on a macOS
runner), and by running our own parsers over them. Facts are marked
**observed** (seen in real files) or **assumed** (from naming, not yet seen).

## 1. Overview

```
shader.metal --(Apple's compiler)--> shader.air --(metallib tool)--> shader.metallib
                                      LLVM bitcode                   container of one module per function
```

A `.metallib` holds one LLVM bitcode module per shader function. The module
for a function contains that function and the helpers it needs.

## 2. The `.metallib` container (observed)

All numbers are little endian.

| Offset | Size | Field |
| --- | --- | --- |
| `0x00` | 4 | magic `MTLB` |
| `0x04` | 2 | platform (`0x8001` seen, macOS) |
| `0x06` | 2 | version, major (2 seen) |
| `0x08` | 2 | version, minor (9 seen) |
| `0x0A` | 6 | not understood (`00 81 1a 00 00 00` seen); kept raw |
| `0x10` | 8 | file size |
| `0x18` | 16 | function list: offset, size |
| `0x28` | 16 | public metadata: offset, size |
| `0x38` | 16 | private metadata: offset, size |
| `0x48` | 16 | bitcode section: offset, size |

The header is `0x58` bytes. The function list starts with a `u32` count. Each
function entry starts with a `u32` entry size (it counts itself) followed by
tags until `ENDT`. A tag is four letters, a `u16` length, then the data. The
size in the header's function list field does not match count and entries
exactly, so OpenMetal uses the count and the entry sizes.

| Tag | Data | Meaning |
| --- | --- | --- |
| `NAME` | zero ended text | function name |
| `TYPE` | `u8` | 0 vertex, 1 fragment, 2 kernel |
| `HASH` | 32 bytes | hash of the function (SHA-256 sized) |
| `MDSZ` | `u64` | size of the function's module in the bitcode section |
| `OFFT` | 3 x `u64` | offsets of public metadata, private metadata, bitcode (relative to their sections) |
| `VERS` | 4 x `u16` | AIR version, then language version (2.8 and 4.0 seen) |
| `ENDT` | none | end of the entry |

The public and private metadata sections were 16 bytes each and unused in every
file seen.

## 3. A function's module (observed)

The bytes at `bitcode section + OFFT[2]`, length `MDSZ`, start with the LLVM
**bitcode wrapper**: five `u32`s: magic `0x0B17C0DE`, version 0, offset (20),
size, CPU type (`0xFFFFFFFF`). The plain bitcode (`BC C0 DE`) follows at the
offset. `MDSZ` is a little larger than offset plus size: the module is padded.

## 4. LLVM bitcode facts (observed)

- Target triple `air64_v28-apple-macosx26.0.0` for the macOS 26 SDK. The data
  layout string has 64-bit pointers and vector alignments of `v96:128:128`
  (a three element float vector is 16 byte aligned).
- Pointers are **typed** (`float addrspace(1)*`), as in LLVM 14 and older.
  LLVM 14's tools (`llvm-dis-14`) read AIR files without complaint.
- Module version 2: names of functions and globals are in the `STRTAB` block
  (the records hold an offset and a size).
- The module metadata strings are stored in the `METADATA_STRINGS` record: a
  count, an offset to the characters, and a blob that holds the string lengths
  (6-bit variable length numbers) followed by all characters joined together.
- Value ids in instructions are **relative** to the current value number, and a
  forward reference carries its type id. `phi` operands are signed relative
  numbers. `alloca` takes an absolute id for its size operand.

## 5. Module-level metadata (observed)

Flags every module carries: `SDK Version`, `wchar_size`, `frame-pointer`,
`air.max_device_buffers`, `air.max_constant_buffers`,
`air.max_threadgroup_buffers`, `air.max_textures`,
`air.max_read_write_textures`, `air.max_samplers`, the compiler version string
(`Apple metal version ...`), and `air.compile.*` options (`denorms_disable`,
`fast_math_enable`, `framebuffer_fetch_enable`).

## 6. Entry points (observed)

Named metadata `air.vertex`, `air.fragment` and `air.kernel` list the shader
functions. Each element is a node with three operands:

```
!air.vertex = !{ !{ <function>, <outputs>, <inputs> } }
```

`<outputs>` and `<inputs>` are lists of nodes. Each node is a flat list of
strings and integers, read left to right.

### Inputs

The first integer of an input node is the **argument index** in the LLVM
function. The first `air.*` word that is not `air.arg_type_name` or
`air.arg_name` names the kind.

| Kind | Stage | Rest of the node (observed unless noted) |
| --- | --- | --- |
| `air.vertex_id` | vertex | `air.arg_type_name "uint"`, `air.arg_name` |
| `air.instance_id` | vertex | observed, same shape as `air.vertex_id` |
| `air.vertex_input` | vertex | `air.location_index`, attribute location, `1`, type and name. `[[stage_in]]` structs are **flattened**: one argument per attribute |
| `air.position` | fragment | `air.center`, `air.no_perspective` |
| `air.fragment_input` | fragment | a `generated(...)` type name, interpolation words (`air.center`, `air.perspective`), type and name. Flattened like vertex input |
| `air.front_facing` | fragment | assumed |
| `air.buffer` | all | see below |
| `air.texture` | all | observed: `air.location_index`, slot, `1`, `air.sample` (access), type name such as `texture2d<float, sample>`, name |
| `air.sampler` | all | observed: `air.location_index`, slot, `1`, type name `sampler`, name |
| `air.thread_position_in_grid`, `air.thread_position_in_threadgroup`, `air.threadgroup_position_in_grid`, `air.threads_per_threadgroup`, `air.threadgroups_per_grid` | kernel | observed: type name `uint`, `uint2` or `uint3`, then the argument name |
| `air.thread_index_in_threadgroup` | kernel | observed: type `uint` |
| `air.thread_index_in_simdgroup`, `air.threads_per_simdgroup` | kernel | observed: type `uint` |
| `air.threads_per_grid` | kernel | assumed from the naming, not seen yet |

A kernel that mixed `uint2` and `uint3` for these built-ins did not compile
(the error text was not saved); the same kernel with one size throughout did.
Use the same vector size for all of them.

For `dispatchThreads` with a grid that is not a multiple of the threadgroup
size, `threads_per_threadgroup` is taken to be the real size of the (smaller)
edge threadgroup. That follows Apple's public description of non-uniform
threadgroups; it has not been checked on hardware.

**Buffer inputs** (observed, in this order, with optional parts):

```
i32 <arg index>, "air.buffer",
["air.buffer_size", i32 <bytes>],              constant buffers had it
"air.location_index", i32 <slot>, i32 1,
"air.read" | "air.read_write",                 ("air.write" is assumed for write-only)
"air.address_space", i32 1 (device) | 2 (constant),
["air.struct_type_info", <node>],              member offsets for structs
"air.arg_type_size", i32 <bytes per element>,
"air.arg_type_align_size", i32 <alignment>,
"air.arg_type_name", "<name>", "air.arg_name", "<name>"
```

`air.location_index` is the Metal buffer index (`[[buffer(n)]]`). `air.read`
means the buffer is `const`.

**Threadgroup memory arguments** (`threadgroup float *p [[threadgroup(0)]]`) are
`air.buffer` items too (observed): `air.address_space` is **3** and
`air.location_index` is the threadgroup slot (the `n` of `[[threadgroup(n)]]`),
with `air.read_write` and the usual size and alignment of one element. The
length in bytes is not in the shader: the program sets it on the encoder
(`setThreadgroupMemoryLength:atIndex:`).

**Atomic buffers** (`device atomic_uint *p`) are `air.buffer` items whose
element is the struct `metal::_atomic` (a wrapper around one integer). They carry
`air.struct_type_info` and no `air.arg_type_size`. In the code the pointer is
converted to a plain `i32 addrspace(1)*` before the atomic call.

### Outputs

| Kind | Stage | Rest of the node |
| --- | --- | --- |
| `air.position` | vertex | type and name |
| `air.vertex_output` | vertex | a `generated(...)` type name, type, name |
| `air.point_size` | vertex | observed: type `float`, name |
| `air.render_target` | fragment | `i32 <render target index>`, `i32 <dual source index>` (observed) |

An unused argument gets the extra word `air.arg_unused` (seen on a `[[position]]` input).

A shader that returns a struct has one output node per member, in member order.
A shader that returns a single value has one node.

## 7. Address spaces (observed unless noted)

| Number | Metal |
| --- | --- |
| 0 | thread (local variables) |
| 1 | `device` (also textures) |
| 2 | `constant` (also samplers) |
| 3 | `threadgroup` (observed: kernel arguments, and variables inside a kernel) |

## 8. Function names in shader code (observed)

| Name | Meaning |
| --- | --- |
| `llvm.lifetime.start.p0i8`, `llvm.lifetime.end.p0i8` | marks the life of a local variable; ignorable |
| `air.fast_sqrt.f32`, `air.fast_rsqrt.f32`, `air.fast_fabs.f32`, `air.fast_floor.f32`, `air.fast_fract.f32`, `air.fast_sin.f32`, `air.fast_cos.f32`, `air.fast_exp.f32`, `air.fast_log.f32`, `air.fast_pow.f32`, `air.fast_fmin.f32`, `air.fast_fmax.f32`, `air.fast_clamp.f32`, `air.fast_saturate.f32` | math with fast-math precision; `.f32` is the element type; vector forms add `v2`, `v3` or `v4` |
| `air.mix.f32`, `air.dot.v3f32` | mix and dot product |
| `air.convert.<dst kind>.<dst type>.<src kind>.<src type>` | numeric conversion. Kinds: `f` float, `s` signed, `u` unsigned. Seen: `f.f32.s.i32`, `f.f32.u.i1`, `f.f32.u.i32`, `s.i32.f.f32` |
| `air.sample_texture_2d.v4f32` | texture sample. Seen signature: `{<4 x float>, i8} (texture*, sampler*, <2 x float> coordinate, i1, <2 x i32> offset, i1, float, float, i32)`; textures are pointers to opaque structs in address space 1, samplers in address space 2 |

**Threadgroup variables.** A `threadgroup float tile[64];` inside a kernel
becomes an internal global variable in address space 3, for example
`@..._tile = internal addrspace(3) global [64 x float] undef`. Every threadgroup
gets its own copy.

**Barrier** (observed): `air.wg.barrier(i32 flags, i32 scope)`. `threadgroup_barrier(mem_flags::mem_threadgroup)`
produced `(2, 1)`: the first number looks like the memory flags (2 is the
threadgroup flag), the second was always 1.

**Atomics** (observed): `air.atomic.global.<op>.<s|u>.<type>(pointer, value, i32 ordering, i32 scope, i1 flag)`
returns the value that was in memory before. Seen: `add.u.i32`, `add.s.i32`,
`max.s.i32`, `min.s.i32`, `xchg.i32` (no sign letter), with ordering 0
(relaxed), scope 2 and flag `true`.
Also seen: `sub.u`, `and.u`, `or.u`, `xor.u`, `max.u`, `min.u`, `load.i32(pointer, order, scope, flag)`
(returns the value) and `store.i32(pointer, value, order, scope, flag)` (returns
void). In threadgroup memory the same operations are named `air.atomic.local.*`
and take `i32 addrspace(3)*` (seen: `add.u`, `load`, `store`).

Compare-exchange: `air.atomic.global.cmpxchg.weak.i32(pointer, i32* expected, i32 desired, i32 success order, i32 failure order, i32 scope, i1 flag)`
**returns the value that was in memory (the old value)**. The success test in
the surrounding code is `result == expected_before_the_call` (seen with expected
5: `icmp eq %result, 5`). When the exchange fails, the call also **writes the old
value into `*expected`**; the compare-exchange loop reads it back for the next
try. Only the `weak` form has been seen.

**SIMD-group functions** (observed). All take the value of the lane; shuffles
take a second `i16` argument (a lane number, or a distance):

| Function | Meaning |
| --- | --- |
| `air.simd_sum.f32`, `air.simd_min.f32`, `air.simd_max.f32` | reduction over the lanes |
| `air.simd_prefix_inclusive_sum.f32`, `air.simd_prefix_exclusive_sum.f32` | running sum over the lanes before (and including) this one |
| `air.simd_broadcast_first.f32` | the value of the first lane |
| `air.simd_shuffle.f32(value, i16 lane)`, `air.simd_shuffle_down.f32(value, i16 delta)`, `air.simd_shuffle_up.f32(value, i16 delta)` | the value of another lane |
| `air.simd_all(i1)`, `air.simd_any(i1)` | `i1` reductions (no type suffix) |
| `air.simd_ballot.i64(i1)` | an `i64` with one bit per lane |

Apple's public description leaves a shuffle to a lane that does not exist
undefined; OpenMetal gives such a lane its own value.

`smoothstep`, `step` and `normalize` did not appear as calls: the compiler
expanded them into ordinary instructions.

## 9. Memory layout in buffers (checked against Apple)

Metal's rules, as OpenMetal computes them (`src/layout.rs`):

- A scalar is aligned to its size.
- A vector is aligned to its size rounded up to a power of two, and occupies
  that much room: `float2` is 8 bytes, `float3` and `float4` are 16 bytes.
- An array packs its elements, each taking its full (padded) size.
- A struct places each member at the next multiple of the member's alignment;
  its size is rounded up to its alignment.
- A `float4x4` is an array of four `float4`.

Every buffer argument carries `air.arg_type_size` and `air.arg_type_align_size`.
OpenMetal compares them with its own result and refuses a buffer when they
disagree, so a layout mistake is reported instead of silently reading wrong data.

Checked against real Apple output (size, alignment): a struct of a `float4x4`
and a `float4` (80, 16, members at 0 and 64); a struct of `float3`, `float`,
a nested `{float2, float}` struct, `float[3]` and `uint` (64, 16); a struct of
two `float3` (32, 16); `float3` (16, 16); `float4` (16, 16); `uint` and
`float` (4, 4). `packed_float3` needs no special case: AIR writes it as
`[3 x float]` (12 bytes, alignment 4).

## 10. Other things seen in real code

- Instructions carry fast-math flags (`fadd fast`). OpenMetal ignores them.
- Calls and loads carry alias metadata (`!alias.scope`, `!noalias`, `!tbaa`)
  and arguments carry attributes (`"air-buffer-no-alias"`). All of it is ignored.
- Pointers into threadgroup variables are passed as constant address
  expressions (`getelementptr inbounds (@var, i64 0, i32 0)` written inside the
  call). In the bitcode they are constant records `CE_INBOUNDS_GEP`:
  `[source type, (type, value id) of the base, then of each index]`.
- The compiler turns small constant arrays and `smoothstep`/`step`/`normalize`
  into ordinary instructions, so they are not calls.

## 11. Not yet known

- The six unknown header bytes.
- The public and private metadata sections (empty so far).
- Details of textures and samplers; the integer forms of the SIMD-group functions; the `strong` compare-exchange; 64-bit atomics.
- Anything about newer Metal 4 features such as argument tables.
