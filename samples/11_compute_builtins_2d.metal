#include <metal_stdlib>
using namespace metal;

// The same built-ins with uint2 everywhere, to learn which combinations the compiler accepts.
kernel void k_builtins_2d(device uint *out [[buffer(0)]],
                          uint2 gid [[thread_position_in_grid]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint2 tpg [[threads_per_threadgroup]],
                          uint2 ng [[threadgroups_per_grid]]) {
    out[gid.y * 8 + gid.x] = gid.x + tid.y + tg.x + tpg.y + ng.x;
}
