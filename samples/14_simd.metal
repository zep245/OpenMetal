#include <metal_stdlib>
using namespace metal;

kernel void k_simd(device float *out [[buffer(0)]],
                   uint gid [[thread_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint simd_size [[threads_per_simdgroup]]) {
    float v = float(gid);
    out[gid] = simd_sum(v) + float(lane) + float(simd_size);
}
