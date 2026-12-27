#include <metal_stdlib>
using namespace metal;

struct VOut { float4 position [[position]]; float size [[point_size]]; };

vertex VOut vs_point(uint vid [[vertex_id]], constant float2 *pos [[buffer(0)]]) {
    VOut o;
    o.position = float4(pos[vid], 0.0f, 1.0f);
    o.size = 4.0f;
    return o;
}

fragment float4 fs_point(float2 pc [[point_coord]]) {
    return float4(pc, 0.0f, 1.0f);
}
