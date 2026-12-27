#include <metal_stdlib>
using namespace metal;

kernel void k_simd_minmax(device int *a [[buffer(0)]],
                          device uint *b [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    int x = a[i];
    uint y = b[i];
    a[i] = simd_min(x) + simd_max(x);
    b[i] = simd_min(y) + simd_max(y);
}

kernel void k_quad(device float *a [[buffer(0)]],
                   uint i [[thread_position_in_grid]],
                   ushort q [[thread_index_in_quadgroup]]) {
    float x = a[i];
    float r = quad_sum(x) + quad_min(x) + quad_max(x);
    r += quad_broadcast(x, ushort(1)) + quad_shuffle(x, ushort(3 - q));
    a[i] = r + quad_prefix_inclusive_sum(x);
}
