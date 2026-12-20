#include <metal_stdlib>
using namespace metal;

kernel void k_atomics(device atomic_uint *counter [[buffer(0)]],
                      device atomic_int *stats [[buffer(1)]],
                      device const int *vals [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[0], vals[gid], memory_order_relaxed);
    atomic_fetch_max_explicit(&stats[1], vals[gid], memory_order_relaxed);
    atomic_fetch_min_explicit(&stats[2], vals[gid], memory_order_relaxed);
}

kernel void k_exchange(device atomic_uint *slot [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    uint expected = 0;
    bool won = atomic_compare_exchange_weak_explicit(slot, &expected, gid + 1, memory_order_relaxed, memory_order_relaxed);
    uint old = atomic_exchange_explicit(slot, 7u, memory_order_relaxed);
    out[gid] = won ? old : expected;
}
