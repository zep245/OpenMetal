#include <metal_stdlib>
using namespace metal;

// Cube arrays, gather on array and cube textures, and anisotropic sampling.
constexpr sampler nearest_s(filter::nearest);
constexpr sampler aniso_s(filter::linear, mip_filter::linear, max_anisotropy(8));

kernel void k_cube_array(texturecube_array<float> cubes [[texture(0)]],
                         device float4 *out [[buffer(0)]],
                         uint i [[thread_position_in_grid]]) {
    out[i] = cubes.sample(nearest_s, float3(1, 0.25, 0.5), i, level(0));
}

kernel void k_gather_array(texture2d_array<float> tex [[texture(0)]],
                           texturecube<float> cube [[texture(1)]],
                           device float4 *out [[buffer(0)]],
                           uint i [[thread_position_in_grid]]) {
    out[2 * i] = tex.gather(nearest_s, float2(0.5, 0.5), i);
    out[2 * i + 1] = cube.gather(nearest_s, float3(1, 0.25, 0.5));
}

kernel void k_aniso(texture2d<float> tex [[texture(0)]],
                    device float4 *out [[buffer(0)]],
                    uint i [[thread_position_in_grid]]) {
    out[i] = tex.sample(aniso_s, float2(0.5, 0.5), gradient2d(float2(0.5, 0), float2(0, 0.0625)));
}
