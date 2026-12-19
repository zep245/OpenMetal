#include <metal_stdlib>
using namespace metal;

struct Uniforms { float4x4 mvp; float4 tint; };
struct VIn  { float3 pos [[attribute(0)]]; };
struct VOut { float4 position [[position]]; float4 color; };

vertex VOut vs_uniforms(VIn in [[stage_in]],
                        constant Uniforms &u [[buffer(1)]],
                        device const float *extra [[buffer(2)]],
                        uint vid [[vertex_id]]) {
    VOut o;
    o.position = u.mvp * float4(in.pos, 1.0f);
    o.color = u.tint * extra[vid];
    return o;
}
