#include <metal_stdlib>
using namespace metal;

struct VOut { float4 pos [[position]]; float4 color; };

vertex VOut vs(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(0, 0.5), float2(-0.5, -0.5), float2(0.5, -0.5) };
    VOut o;
    o.pos = float4(p[vid], 0, 1);
    o.color = float4(1, 0, 0, 1);
    return o;
}

fragment float4 fs(VOut in [[stage_in]]) { return in.color; }
