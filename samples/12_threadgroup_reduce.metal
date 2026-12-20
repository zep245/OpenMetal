#include <metal_stdlib>
using namespace metal;

// Threadgroup memory passed as an argument ([[threadgroup(0)]]) and a barrier in a loop.
kernel void k_reduce(device const float *in [[buffer(0)]],
                     device float *out [[buffer(1)]],
                     threadgroup float *scratch [[threadgroup(0)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint gid [[thread_position_in_grid]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint tpg [[threads_per_threadgroup]]) {
    scratch[tid] = in[gid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (tid < s) {
            scratch[tid] += scratch[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out[tg] = scratch[0];
    }
}

// A fixed-size threadgroup array declared inside the kernel.
kernel void k_static_tile(device float *out [[buffer(0)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float tile[64];
    tile[tid] = float(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tg * 64 + tid] = tile[63 - tid];
}
