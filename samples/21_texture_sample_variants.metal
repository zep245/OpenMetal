#include <metal_stdlib>
using namespace metal;

struct VOut { float4 position [[position]]; float2 uv; };

constexpr sampler linear_repeat(filter::linear, address::repeat, mip_filter::linear);
constexpr sampler nearest_clamp(filter::nearest, address::clamp_to_edge);

fragment float4 fs_sample_variants(VOut in [[stage_in]],
                                   texture2d<float> tex [[texture(0)]],
                                   texture2d_array<float> layers [[texture(1)]]) {
    float4 a = tex.sample(linear_repeat, in.uv);
    float4 b = tex.sample(linear_repeat, in.uv, level(2.0f));
    float4 c = tex.sample(nearest_clamp, in.uv, bias(0.5f));
    float4 d = tex.sample(linear_repeat, in.uv, gradient2d(dfdx(in.uv), dfdy(in.uv)));
    float4 e = layers.sample(linear_repeat, in.uv, 1);
    return a + b + c + d + e;
}
