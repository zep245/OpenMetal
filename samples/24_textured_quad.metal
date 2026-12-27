#include <metal_stdlib>
using namespace metal;

// A vertex shader that outputs texture coordinates, so samplers can be tested through a draw.
struct VOut { float4 position [[position]]; float2 uv; };

vertex VOut vs_quad(uint vid [[vertex_id]]) {
    VOut o;
    float2 uv = float2(vid & 1, (vid >> 1) & 1);
    o.position = float4(uv * 2.0f - 1.0f, 0.0f, 1.0f);
    o.uv = uv;
    return o;
}

fragment float4 fs_quad(VOut in [[stage_in]],
                        texture2d<float> tex [[texture(0)]],
                        sampler smp [[sampler(0)]]) {
    return tex.sample(smp, in.uv);
}
