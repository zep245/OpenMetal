#include <metal_stdlib>
using namespace metal;

// Reading and writing textures from a compute kernel, and asking for their size.
kernel void k_texture_copy(texture2d<float, access::read> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= src.get_width() || gid.y >= src.get_height()) {
        return;
    }
    float4 c = src.read(gid);
    dst.write(float4(c.bgr, c.a) * 0.5f, gid);
}
