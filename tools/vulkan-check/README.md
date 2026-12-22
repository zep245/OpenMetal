# Vulkan check

The SPIR-V translator is normally checked with `spirv-val`, which only proves
that the output is *valid*. This tool proves that it is *right*: it runs each
compute kernel twice with the same random inputs,

1. on the CPU backend (`examples/cpu_run.rs`), and
2. as translated SPIR-V on a real Vulkan device (`vkrun.c`, a small C program),

and compares every output buffer. It covers the 12 control-flow shaders and
the real kernels from `tests/data/samples` that only use buffers, atomics, threadgroup
memory and barriers, SIMD-group functions (the CPU backend is told to use the device's subgroup size, and the lanes whose result Metal leaves undefined are skipped), plus `k_texture_copy`, which reads and writes images
(`vkimg.c`, a second small runner).

Kernels whose result depends on thread order are compared in a way that ignores
the order (a sorted copy, or skipping the one value that "the last thread wins").

## Run it

You need a Vulkan device. For a software one on Ubuntu:

```
sudo apt-get install mesa-vulkan-drivers libvulkan-dev vulkan-tools spirv-tools gcc
cargo build --release --examples
gcc -O1 -o tools/vulkan-check/vkrun tools/vulkan-check/vkrun.c -lvulkan
gcc -O1 -o tools/vulkan-check/vkimg tools/vulkan-check/vkimg.c -lvulkan
python3 tools/vulkan-check/run.py
```

Result: one line per kernel (`SAME` or the first difference) and an exit code of 0
only when everything matches. The `Vulkan check` workflow does exactly this.

## Notes

- The tool needs Vulkan 1.1 (storage buffers in the core) and does not need
  any optional feature.
- Dispatch sizes are whole multiples of the threadgroup size, because Vulkan
  runs every thread of a full group while `dispatchThreads` in Metal makes the
  last group smaller.
- Only the compute texture kernel is run. Sampling (`sample`, `sample_compare`, gradients, cube maps)
  happens in fragment shaders, which need a graphics pipeline; those four shaders are checked with
  `spirv-val` and by reading the output, not executed.
