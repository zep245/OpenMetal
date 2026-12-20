#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 position [[position]];
    float4 color [[flat]];
    float  pointSize [[point_size]];
};

vertex VOut vs_inst(uint vid [[vertex_id]],
                    uint iid [[instance_id]],
                    constant float4 *offsets [[buffer(0)]],
                    device const packed_float3 *positions [[buffer(1)]]) {
    VOut o;
    float3 p = positions[vid];
    o.position = float4(p, 1.0f) + offsets[iid];
    o.color = float4(float(iid) * 0.1f, 0.5f, 0.25f, 1.0f);
    o.pointSize = 4.0f;
    return o;
}
