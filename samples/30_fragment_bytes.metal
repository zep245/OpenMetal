#include <metal_stdlib>
using namespace metal;

fragment float4 fs_color(constant float4 &color [[buffer(0)]]) {
    return color;
}
