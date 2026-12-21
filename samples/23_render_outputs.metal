#include <metal_stdlib>
using namespace metal;

struct VOut { float4 position [[position]]; float4 color; };

struct FOut {
    float4 color0 [[color(0)]];
    float4 color1 [[color(1)]];
    float depth [[depth(any)]];
};

fragment FOut fs_outputs(VOut in [[stage_in]],
                         uint primitive [[primitive_id]],
                         bool front [[front_facing]]) {
    if (in.color.a < 0.1f) {
        discard_fragment();
    }
    FOut o;
    o.color0 = front ? in.color : in.color.bgra;
    o.color1 = float4(float(primitive), 0.0f, 0.0f, 1.0f);
    o.depth = in.position.z * 0.5f;
    return o;
}
