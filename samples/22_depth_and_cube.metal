#include <metal_stdlib>
using namespace metal;

struct VOut { float4 position [[position]]; float3 dir; float2 uv; };

constexpr sampler cmp_sampler(filter::linear, compare_func::less_equal);
constexpr sampler plain(filter::linear);

fragment float4 fs_depth_cube(VOut in [[stage_in]],
                              depth2d<float> shadow [[texture(0)]],
                              texturecube<float> sky [[texture(1)]]) {
    float lit = shadow.sample_compare(cmp_sampler, in.uv, 0.5f);
    float4 env = sky.sample(plain, in.dir);
    return env * lit;
}
