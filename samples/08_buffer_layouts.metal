#include <metal_stdlib>
using namespace metal;

struct Inner    { float2 a; float b; };
struct Params   { float3 dir; float scale; Inner inner; float weights[3]; uint count; };
struct Particle { float3 pos; float3 vel; };

kernel void k_layouts(constant Params &p [[buffer(0)]],
                      device Particle *ps [[buffer(1)]],
                      device float3 *dirs [[buffer(2)]],
                      device const uint *idx [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    Particle q = ps[gid];
    q.pos += q.vel * p.scale + p.dir * p.inner.b + p.inner.a.x * p.weights[gid % 3];
    ps[gid] = q;
    dirs[idx[gid]] = q.pos;
}
