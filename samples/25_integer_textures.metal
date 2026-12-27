#include <metal_stdlib>
using namespace metal;

kernel void k_uint_texture(texture2d<uint, access::read> src [[texture(0)]],
                           texture2d<uint, access::write> dst [[texture(1)]],
                           uint2 p [[thread_position_in_grid]]) {
    dst.write(src.read(p) + uint4(1, 2, 3, 4), p);
}

kernel void k_int_texture(texture2d<int, access::read> src [[texture(0)]],
                          texture2d<int, access::write> dst [[texture(1)]],
                          uint2 p [[thread_position_in_grid]]) {
    dst.write(-src.read(p), p);
}
