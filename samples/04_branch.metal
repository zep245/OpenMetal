#include <metal_stdlib>
using namespace metal;

fragment float4 fs_branch(float4 pos [[position]]) {
    float acc = 0.0f;
    for (int i = 0; i < int(pos.x) % 8; ++i) {
        acc += float(i) * 0.1f;
    }
    if (pos.y > 100.0f) {
        acc *= 2.0f;
    } else {
        acc += 1.0f;
    }
    return float4(acc, 0.0f, 0.0f, 1.0f);
}
