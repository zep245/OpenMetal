#include <metal_stdlib>
using namespace metal;

kernel void k_gather(texture2d<float> tex [[texture(0)]],
                     depth2d<float> depth [[texture(1)]],
                     sampler smp [[sampler(0)]],
                     device float4 *out [[buffer(0)]],
                     constant float2 &uv [[buffer(1)]]) {
    constexpr sampler cmp(compare_func::less_equal);
    out[0] = tex.gather(smp, uv);
    out[1] = tex.gather(smp, uv, int2(1, 0), component::y);
    out[2] = depth.gather(smp, uv);
    out[3] = depth.gather_compare(cmp, uv, 0.5f);
}
