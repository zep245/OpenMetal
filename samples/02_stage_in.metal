#include <metal_stdlib>
using namespace metal;

struct VIn  { float3 position [[attribute(0)]]; float4 color [[attribute(1)]]; };
struct VOut { float4 position [[position]]; float4 color; };

vertex VOut vs_main(VIn in [[stage_in]]) {
    VOut o;
    o.position = float4(in.position, 1.0f);
    o.color = in.color;
    return o;
}

fragment float4 fs_main(VOut in [[stage_in]]) { return in.color; }
