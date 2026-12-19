#include <metal_stdlib>
using namespace metal;

fragment float4 fs_math(float4 pos [[position]]) {
    float2 uv = pos.xy * 0.01f;
    float a = sin(uv.x) * cos(uv.y);
    float b = sqrt(abs(a)) + pow(abs(uv.x) + 0.5f, 2.2f);
    float3 v = normalize(float3(uv, 1.0f));
    float d = dot(v, float3(0.3f, 0.5f, 0.8f));
    float m = mix(a, b, 0.25f);
    float c = clamp(m, 0.0f, 1.0f);
    float s = smoothstep(0.1f, 0.9f, d) + step(0.5f, a) + floor(b) + fract(b)
            + min(a, b) + max(a, b) + saturate(m) + rsqrt(b + 1.0f) + exp(a) + log(b + 1.0f);
    return float4(c, d, s, 1.0f);
}
