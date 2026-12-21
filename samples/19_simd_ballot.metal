#include <metal_stdlib>
using namespace metal;

kernel void k_ballot(device uint *out [[buffer(0)]],
                     uint gid [[thread_position_in_grid]]) {
    simd_vote v = simd_ballot(gid > 3);
    out[gid] = uint(static_cast<simd_vote::vote_t>(v));
}
