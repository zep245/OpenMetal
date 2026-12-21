#include <metal_stdlib>
using namespace metal;

kernel void k_simd_more(device float *out [[buffer(0)]],
                        uint gid [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    float v = float(gid);
    float a = simd_min(v) + simd_max(v);
    float b = simd_prefix_inclusive_sum(v) + simd_prefix_exclusive_sum(v);
    float c = simd_broadcast_first(v) + simd_shuffle(v, ushort(lane ^ 1))
            + simd_shuffle_down(v, 1) + simd_shuffle_up(v, 1);
    float d = float(simd_all(v >= 0.0f)) + float(simd_any(v > 40.0f));
    out[gid] = a + b + c + d;
}
