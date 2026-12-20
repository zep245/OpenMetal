#include <metal_stdlib>
using namespace metal;

// All grid attributes use the same vector size (uint3).
kernel void k_builtins(device uint *out [[buffer(0)]],
                       uint3 gid [[thread_position_in_grid]],
                       uint3 tid [[thread_position_in_threadgroup]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint idx [[thread_index_in_threadgroup]],
                       uint3 tpg [[threads_per_threadgroup]],
                       uint3 ng [[threadgroups_per_grid]]) {
    out[gid.x] = gid.x + tid.y + tg.x + idx + tpg.z + ng.x;
}
