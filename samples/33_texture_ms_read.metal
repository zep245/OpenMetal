#include <metal_stdlib>
using namespace metal;

// Reading the samples of a multisample texture in a shader.
kernel void k_ms_read(texture2d_ms<float, access::read> src [[texture(0)]],
                      device float4 *out [[buffer(0)]],
                      uint2 p [[thread_position_in_grid]],
                      uint2 size [[threads_per_grid]]) {
    float4 sum = 0;
    for (uint s = 0; s < src.get_num_samples(); s++) {
        sum += src.read(p, s);
    }
    out[p.y * size.x + p.x] = sum + float4(src.get_width(), src.get_height(), src.get_num_samples(), 0);
}

kernel void k_ms_depth(depth2d_ms<float, access::read> src [[texture(0)]],
                       device float *out [[buffer(0)]],
                       uint p [[thread_position_in_grid]]) {
    out[p] = src.read(uint2(0, 0), p);
}
