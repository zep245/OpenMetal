#include <metal_stdlib>
using namespace metal;

// Per-sample shading and the sample mask.
struct SOut {
    float4 color [[color(0)]];
    uint mask [[sample_mask]];
};

vertex float4 vs_cover(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
    return float4(p[vid], 0, 1);
}

fragment float4 fs_per_sample(float4 pos [[position]], uint s [[sample_id]]) {
    return float4(float(s) / 4.0, fract(pos.x), fract(pos.y), 1);
}

fragment SOut fs_mask(float4 pos [[position]], uint covered [[sample_mask]]) {
    SOut o;
    o.color = float4(float(covered) / 15.0, 0, 0, 1);
    o.mask = 5;
    return o;
}
