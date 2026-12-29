#include <metal_stdlib>
using namespace metal;

kernel void k_texture_1d(texture1d<float, access::read> src [[texture(0)]],
                         texture1d<float, access::write> dst [[texture(1)]],
                         uint x [[thread_position_in_grid]]) {
    dst.write(src.read(x) * 0.5f, x);
}

kernel void k_texture_3d(texture3d<float, access::read> src [[texture(0)]],
                         texture3d<float, access::write> dst [[texture(1)]],
                         uint3 p [[thread_position_in_grid]]) {
    dst.write(src.read(p) * 0.5f, p);
}

kernel void k_sample_1d_3d(texture1d<float> line [[texture(0)]],
                           texture3d<float> volume [[texture(1)]],
                           sampler smp [[sampler(0)]],
                           device float4 *out [[buffer(0)]]) {
    out[0] = line.sample(smp, 0.5f);
    out[1] = volume.sample(smp, float3(0.5f));
    out[2] = float4(line.get_width(), volume.get_width(), volume.get_height(), volume.get_depth());
}
