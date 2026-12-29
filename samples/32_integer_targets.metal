#include <metal_stdlib>
using namespace metal;

// Fragment outputs of integer type, for integer colour attachments.
struct IntOut {
    uint4 u [[color(0)]];
    int4 i [[color(1)]];
};

vertex float4 vs_full(uint vid [[vertex_id]]) {
    float2 p[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
    return float4(p[vid], 0, 1);
}

fragment IntOut fs_integer(float4 pos [[position]]) {
    IntOut o;
    o.u = uint4(uint2(pos.xy), 300u, 4000000000u);
    o.i = int4(-int2(pos.xy), -300, 7);
    return o;
}
